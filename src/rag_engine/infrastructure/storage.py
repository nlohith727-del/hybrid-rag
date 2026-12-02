"""Safe local file storage utilities for uploaded documents."""

from __future__ import annotations

import re
from pathlib import Path

_SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]")


def sanitize_filename(filename: str | None) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    if not filename:
        return "document.pdf"
    base_name = Path(filename).name
    cleaned = _SAFE_FILENAME_PATTERN.sub("_", base_name).strip("._")
    return cleaned or "document.pdf"


def save_document_bytes(
    upload_dir: Path, document_id: str, content: bytes
) -> Path:
    """Persist validated PDF bytes inside `upload_dir` under a UUID filename.

    Args:
        upload_dir: Base directory configured for document storage.
        document_id: Unique UUIDv4 string assigned to the document.
        content: Raw PDF bytes.

    Returns:
        Path where the PDF was saved.
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = upload_dir.resolve()
    target_name = f"{document_id}.pdf"
    resolved_target = (resolved_dir / target_name).resolve()

    if resolved_target.parent != resolved_dir:
        raise ValueError("Resolved upload path escaped the configured upload directory.")

    resolved_target.write_bytes(content)
    return upload_dir / target_name
