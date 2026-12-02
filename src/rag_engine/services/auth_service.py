"""Authentication service: scrypt passwords, HS256 bearer tokens, and API keys."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
import uuid
from datetime import datetime, timezone

from rag_engine.core.exceptions import AuthenticationError
from rag_engine.infrastructure.user_store import StoredUser, UserStore
from rag_engine.schemas.auth import (
    APIKeyCreateResponse,
    APIKeyRecord,
    TokenResponse,
    UserProfile,
)
from rag_engine.schemas.registry import UserContext


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a password with per-user random salt using memory-hard scrypt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return digest.hex(), salt.hex()


def hash_api_key(raw_key: str) -> str:
    """Hash a raw API key with SHA-256 before persistence or lookup."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class AuthService:
    """Manages user registration, login, signed tokens, and API keys."""

    def __init__(
        self,
        user_store: UserStore,
        signing_secret: str,
        token_expire_minutes: int = 60,
    ) -> None:
        if not signing_secret:
            raise ValueError("signing_secret must not be empty.")
        self._store = user_store
        self._secret = signing_secret.encode("utf-8")
        self._expire_seconds = token_expire_minutes * 60

    def register_user(
        self,
        username: str,
        password: str,
        roles: list[str] | None = None,
        allow_privileged_roles: bool = False,
    ) -> UserProfile:
        """Create a new user with salted scrypt hash; block self-assigned admin."""
        requested_roles = [r.strip().lower() for r in (roles or ["reader"]) if r.strip()]
        if not allow_privileged_roles:
            requested_roles = [r for r in requested_roles if r != "admin"]
        if not requested_roles:
            requested_roles = ["reader"]

        pw_hash, salt_hex = hash_password(password)
        user = StoredUser(
            user_id=str(uuid.uuid4()),
            username=username.strip(),
            password_hash=pw_hash,
            salt=salt_hex,
            roles=sorted(set(requested_roles)),
            is_active=True,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        return self._store.create_user(user)

    def create_access_token(self, user: StoredUser) -> TokenResponse:
        """Issue an HMAC-SHA256 signed JWT-compatible access token."""
        now = int(time.time())
        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "sub": user.user_id,
            "username": user.username,
            "roles": user.roles,
            "iat": now,
            "exp": now + self._expire_seconds,
        }
        signing_input = ".".join(
            [
                _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8")),
                _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")),
            ]
        )
        signature = hmac.new(
            self._secret,
            signing_input.encode("ascii"),
            hashlib.sha256,
        ).digest()
        token = f"{signing_input}.{_b64url_encode(signature)}"
        return TokenResponse(
            access_token=token,
            expires_in_seconds=self._expire_seconds,
            user=user.to_profile(),
        )

    def authenticate_user(self, username: str, password: str) -> TokenResponse:
        """Verify username and password in constant time and issue a Bearer token."""
        user = self._store.get_user_by_username(username.strip())
        if user is None or not user.is_active:
            raise AuthenticationError("Invalid username or password.")

        computed_hash, _ = hash_password(password, salt_hex=user.salt)
        if not hmac.compare_digest(computed_hash, user.password_hash):
            raise AuthenticationError("Invalid username or password.")

        return self.create_access_token(user)

    def verify_bearer_token(self, token: str) -> UserContext:
        """Validate HS256 token signature and expiration and return UserContext."""
        parts = token.strip().split(".")
        if len(parts) != 3:
            raise AuthenticationError("Malformed Bearer token.")

        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(
            self._secret, signing_input, hashlib.sha256
        ).digest()

        try:
            provided_sig = _b64url_decode(sig_b64)
        except Exception as exc:
            raise AuthenticationError("Invalid Bearer token signature.") from exc

        if not hmac.compare_digest(expected_sig, provided_sig):
            raise AuthenticationError("Invalid Bearer token signature.")

        try:
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise AuthenticationError("Invalid Bearer token payload.") from exc

        exp = payload.get("exp")
        if not isinstance(exp, int) or int(time.time()) >= exp:
            raise AuthenticationError("Bearer token has expired.")

        user_id = str(payload.get("sub", "")).strip()
        if not user_id:
            raise AuthenticationError("Bearer token missing subject.")

        roles = [str(r).lower() for r in payload.get("roles", [])]
        return UserContext(user_id=user_id, roles=roles)

    def create_api_key(
        self,
        user: UserContext,
        name: str,
        scopes: list[str] | None = None,
    ) -> APIKeyCreateResponse:
        """Generate a new API key, storing only its SHA-256 hash."""
        if user.user_id == "anonymous":
            raise AuthenticationError("Authentication required to create an API key.")

        raw_key = f"rag_live_{secrets.token_urlsafe(24)}"
        record = APIKeyRecord(
            key_id=str(uuid.uuid4()),
            name=name.strip(),
            key_prefix=raw_key[:14],
            user_id=user.user_id,
            roles=list(user.roles),
            scopes=list(scopes or ["read", "write"]),
            revoked=False,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._store.save_api_key(record, key_hash=hash_api_key(raw_key))
        return APIKeyCreateResponse(key=record, api_key=raw_key)

    def verify_api_key(self, raw_key: str) -> UserContext:
        """Verify an API key hash and confirm it has not been revoked."""
        record = self._store.get_api_key_by_hash(hash_api_key(raw_key.strip()))
        if record is None or record.revoked:
            raise AuthenticationError("Invalid or revoked API key.")
        return UserContext(user_id=record.user_id, roles=record.roles)
