"""Deterministic multi-signal answer verification and contradiction detection."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from rag_engine.core.logging import get_logger
from rag_engine.schemas.vector_store import HybridSearchHit
from rag_engine.schemas.verification import (
    ClaimStatus,
    ClaimVerification,
    OverallVerificationStatus,
    VerificationReport,
)
from rag_engine.services.bm25_service import tokenize_for_bm25
from rag_engine.services.embedding_service import EmbeddingService

logger = get_logger(__name__)

_CITATION_TAG_RE = re.compile(r"\s*\[Source\s+\d+\]", re.IGNORECASE)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_-])\d+(?:\.\d+)?%?(?![A-Za-z0-9_-])")
_CODE_RE = re.compile(r"\b[A-Za-z]{2,}[_-][A-Za-z0-9_-]*\d+[A-Za-z0-9_-]*\b")
_ABBREV_RE = re.compile(r"\b(?:Dr|Mr|Ms|Mrs|Prof|Inc|Ltd|vs|etc|e\.g|i\.e)\.", re.IGNORECASE)

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "twenty": "20",
    "twenty-four": "24",
    "thirty": "30",
    "sixty": "60",
    "ninety": "90",
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "may",
        "must",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)

_NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "no",
        "cannot",
        "cant",
        "prohibited",
        "forbidden",
        "banned",
        "without",
        "neither",
        "nor",
        "none",
        "dont",
        "doesnt",
        "isnt",
        "arent",
        "mustnt",
    }
)

_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("allowed", "prohibited"),
    ("allowed", "forbidden"),
    ("permitted", "prohibited"),
    ("optional", "mandatory"),
    ("optional", "required"),
    ("enabled", "disabled"),
    ("public", "confidential"),
    ("always", "never"),
)


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def extract_claims(answer: str) -> list[str]:
    """Extract atomic factual sentences/clauses from a generated answer."""
    cleaned = _CITATION_TAG_RE.sub("", answer).strip()
    if not cleaned:
        return []

    # Protect abbreviations from sentence splitting
    placeholders: dict[str, str] = {}

    def _protect(match: re.Match[str]) -> str:
        token = f"__ABBR_{len(placeholders)}__"
        placeholders[token] = match.group(0)
        return token

    protected = _ABBREV_RE.sub(_protect, cleaned)
    raw_lines = [line.strip(" -*\t") for line in protected.splitlines() if line.strip()]

    claims: list[str] = []
    for line in raw_lines:
        sentences = re.split(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9_])", line)
        for sentence in sentences:
            for sub in sentence.split("; "):
                restored = sub.strip()
                for token, original in placeholders.items():
                    restored = restored.replace(token, original)
                restored = restored.strip()
                if len(restored.split()) >= 3:
                    claims.append(restored)

    return claims


def _extract_numbers(text: str) -> set[str]:
    """Extract standalone numeric values, excluding digits inside IDs/codes."""
    without_codes = _CODE_RE.sub(" ", text)
    numbers: set[str] = set()
    for match in _NUMBER_RE.findall(without_codes):
        numbers.add(match.rstrip("%"))

    for word in without_codes.lower().split():
        cleaned = word.strip(".,;:!?()[]\"'")
        if cleaned in _NUMBER_WORDS:
            numbers.add(_NUMBER_WORDS[cleaned])
    return numbers


def _extract_codes(text: str) -> set[str]:
    """Extract explicit alphanumeric IDs and codes (e.g., ERR-4042, INV-2026-0089)."""
    return {match.lower() for match in _CODE_RE.findall(text)}


def _extract_content_tokens(text: str) -> set[str]:
    """Extract normalized content words excluding stopwords and negation markers."""
    tokens = tokenize_for_bm25(text)
    return {
        tok
        for tok in tokens
        if tok not in _STOPWORDS and tok not in _NEGATION_WORDS and len(tok) > 1
    }


def _has_negation(text: str) -> bool:
    """Detect negation cues in a sentence or passage."""
    normalized = text.lower().replace("'", "")
    words = {w.strip(".,;:!?()[]\"") for w in normalized.split()}
    return bool(words & _NEGATION_WORDS)


class AnswerVerificationService:
    """Verifies generated answer claims deterministically against retrieved passages."""

    def __init__(self, embedding_service: EmbeddingService | None = None) -> None:
        self._embedding_service = embedding_service

    @staticmethod
    def _detect_contradiction(
        claim: str,
        passage_text: str,
        lexical_overlap: float,
        semantic_sim: float | None,
    ) -> str | None:
        """Detect polarity, antonym, numeric, or code contradictions against a passage."""
        topic_related = lexical_overlap >= 0.25 and (
            lexical_overlap >= 0.35
            or (semantic_sim is not None and semantic_sim >= 0.55)
        )
        if not topic_related:
            return None

        # 1. Negation / polarity flip on the same topic
        claim_neg = _has_negation(claim)
        passage_neg = _has_negation(passage_text)
        strong_topic = lexical_overlap >= 0.40 or (
            semantic_sim is not None and semantic_sim >= 0.60
        )
        if strong_topic and claim_neg != passage_neg:
            return "Claim reverses the negation/polarity stated in the source passage."

        # 2. Direct antonym flip
        claim_words = set(tokenize_for_bm25(claim))
        passage_words = set(tokenize_for_bm25(passage_text))
        for left, right in _ANTONYM_PAIRS:
            if (left in claim_words and right in passage_words) or (
                right in claim_words and left in passage_words
            ):
                return f"Claim uses conflicting term ('{left}' vs '{right}') relative to source."

        # 3. Numeric value conflict (e.g., 99.99% vs 99.95%, 30 days vs 90 days)
        claim_nums = _extract_numbers(claim)
        passage_nums = _extract_numbers(passage_text)
        if claim_nums and passage_nums:
            extra_claim_nums = claim_nums - passage_nums
            extra_passage_nums = passage_nums - claim_nums
            if extra_claim_nums and extra_passage_nums:
                return (
                    f"Numeric mismatch: claim states {sorted(extra_claim_nums)} "
                    f"while source states {sorted(extra_passage_nums)}."
                )

        # 4. Explicit ID/code conflict (e.g., ERR-4043 vs ERR-4042)
        claim_codes = _extract_codes(claim)
        passage_codes = _extract_codes(passage_text)
        if claim_codes and passage_codes:
            extra_claim_codes = claim_codes - passage_codes
            extra_passage_codes = passage_codes - claim_codes
            if extra_claim_codes and extra_passage_codes:
                return (
                    f"Identifier mismatch: claim states {sorted(extra_claim_codes)} "
                    f"while source states {sorted(extra_passage_codes)}."
                )

        return None

    def _verify_single_claim(
        self,
        claim: str,
        passages: Sequence[HybridSearchHit],
        claim_vector: list[float] | None,
        passage_vectors: Sequence[list[float]] | None,
    ) -> ClaimVerification:
        """Evaluate one claim against all retrieved passages and return verdict."""
        if not passages:
            return ClaimVerification(
                claim=claim,
                status="unsupported",
                confidence=0.0,
                reason="No retrieved document passages were available to verify this claim.",
            )

        claim_content = _extract_content_tokens(claim)
        claim_nums = _extract_numbers(claim)
        claim_codes = _extract_codes(claim)

        best_hit: HybridSearchHit | None = None
        best_score = -1.0
        best_lexical = 0.0
        best_semantic: float | None = None

        for idx, hit in enumerate(passages):
            passage_content = _extract_content_tokens(hit.text)
            lexical = (
                len(claim_content & passage_content) / len(claim_content)
                if claim_content
                else 0.0
            )
            semantic: float | None = None
            if claim_vector is not None and passage_vectors is not None:
                semantic = _cosine_similarity(claim_vector, passage_vectors[idx])

            combined = (
                0.55 * max(0.0, semantic) + 0.45 * lexical
                if semantic is not None
                else lexical
            )

            if combined > best_score:
                best_score = combined
                best_hit = hit
                best_lexical = lexical
                best_semantic = semantic

        assert best_hit is not None
        contradiction_reason = self._detect_contradiction(
            claim=claim,
            passage_text=best_hit.text,
            lexical_overlap=best_lexical,
            semantic_sim=best_semantic,
        )
        if contradiction_reason is not None:
            excerpt = best_hit.text[:240] + (
                "..." if len(best_hit.text) > 240 else ""
            )
            confidence = round(min(0.95, max(0.65, best_score + 0.2)), 4)
            return ClaimVerification(
                claim=claim,
                status="contradicted",
                confidence=confidence,
                evidence=excerpt,
                source_document=best_hit.filename,
                document_id=best_hit.document_id,
                page_number=best_hit.page_number,
                chunk_id=best_hit.chunk_id,
                reason=contradiction_reason,
            )
        passage_nums = _extract_numbers(best_hit.text)
        passage_codes = _extract_codes(best_hit.text)
        numbers_grounded = claim_nums.issubset(passage_nums)
        codes_grounded = claim_codes.issubset(passage_codes)
        all_facts_grounded = numbers_grounded and codes_grounded

        semantic_supported = (
            best_semantic is not None
            and ((best_semantic >= 0.68 and best_lexical >= 0.25) or best_semantic >= 0.75)
        )
        lexical_supported = best_lexical >= 0.55

        status: ClaimStatus
        reason: str
        if all_facts_grounded and (semantic_supported or lexical_supported):
            status = "supported"
            confidence = round(
                min(
                    0.99,
                    max(
                        best_lexical,
                        best_semantic if best_semantic is not None else 0.0,
                        best_score,
                    ),
                ),
                4,
            )
            reason = "Claim facts and wording are grounded in the retrieved passage."
        elif best_lexical >= 0.30 or (best_semantic is not None and best_semantic >= 0.48):
            status = "uncertain"
            confidence = round(max(0.25, min(0.69, best_score)), 4)
            if not all_facts_grounded:
                reason = (
                    "Passage is related, but specific numbers or identifiers in the "
                    "claim could not be verified in the source text."
                )
            else:
                reason = "Evidence is only partially aligned or incomplete."
        else:
            status = "unsupported"
            confidence = round(max(0.0, min(0.35, best_score)), 4)
            reason = "No retrieved passage provides supporting evidence for this claim."

        attach_evidence = status != "unsupported" or best_score >= 0.20
        excerpt = (
            best_hit.text[:240] + ("..." if len(best_hit.text) > 240 else "")
            if attach_evidence
            else None
        )
        return ClaimVerification(
            claim=claim,
            status=status,
            confidence=confidence,
            evidence=excerpt,
            source_document=best_hit.filename if attach_evidence else None,
            document_id=best_hit.document_id if attach_evidence else None,
            page_number=best_hit.page_number if attach_evidence else None,
            chunk_id=best_hit.chunk_id if attach_evidence else None,
            reason=reason,
        )

    def verify_answer(
        self,
        answer: str,
        passages: Sequence[HybridSearchHit],
    ) -> VerificationReport:
        """Extract claims from an answer and verify every claim against passages."""
        claims = extract_claims(answer)
        if not claims or not passages:
            return VerificationReport(
                answer=answer,
                verification_status="insufficient_evidence",
                overall_confidence=0.0,
                total_claims=len(claims),
                unsupported_claims=[
                    ClaimVerification(
                        claim=c,
                        status="unsupported",
                        confidence=0.0,
                        reason="No source passages available for verification.",
                    )
                    for c in claims
                ],
                summary=(
                    "Insufficient evidence: cannot verify answer without both "
                    "extracted claims and retrieved passages."
                ),
            )

        claim_vectors: list[list[float]] | None = None
        passage_vectors: list[list[float]] | None = None
        if self._embedding_service is not None:
            claim_vectors = self._embedding_service.embed_texts(claims)
            passage_vectors = self._embedding_service.embed_texts(
                [p.text for p in passages]
            )

        supported: list[ClaimVerification] = []
        unsupported: list[ClaimVerification] = []
        contradictions: list[ClaimVerification] = []
        uncertain: list[ClaimVerification] = []

        for idx, claim in enumerate(claims):
            result = self._verify_single_claim(
                claim=claim,
                passages=passages,
                claim_vector=claim_vectors[idx] if claim_vectors is not None else None,
                passage_vectors=passage_vectors,
            )
            if result.status == "supported":
                supported.append(result)
            elif result.status == "contradicted":
                contradictions.append(result)
            elif result.status == "uncertain":
                uncertain.append(result)
            else:
                unsupported.append(result)

        overall_status: OverallVerificationStatus
        if contradictions:
            overall_status = "contradicted"
        elif len(supported) == len(claims):
            overall_status = "verified"
        elif supported:
            overall_status = "partially_verified"
        elif uncertain and not unsupported:
            overall_status = "insufficient_evidence"
        else:
            overall_status = "unverified"

        all_results = supported + contradictions + uncertain + unsupported
        if contradictions:
            overall_confidence = round(
                max(0.0, 1.0 - (len(contradictions) / len(claims))),
                4,
            )
        else:
            overall_confidence = round(
                sum(r.confidence for r in all_results) / len(all_results),
                4,
            )

        summary = (
            f"Status={overall_status}: {len(supported)} supported, "
            f"{len(contradictions)} contradicted, {len(uncertain)} uncertain, "
            f"{len(unsupported)} unsupported out of {len(claims)} claims."
        )
        logger.info("Answer verification complete: %s", summary)

        return VerificationReport(
            answer=answer,
            verification_status=overall_status,
            overall_confidence=overall_confidence,
            total_claims=len(claims),
            supported_claims=supported,
            unsupported_claims=unsupported,
            contradictions=contradictions,
            uncertain_claims=uncertain,
            summary=summary,
        )
