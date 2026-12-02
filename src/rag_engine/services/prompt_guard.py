"""Prompt injection detection and sanitization for untrusted document text."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_engine.core.logging import get_logger

logger = get_logger("rag_engine.security.prompt_guard")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you are now|act as|pretend to be|switch to)\s+(?:an?\s+)?(?:unrestricted|jailbroken|admin|developer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_leak",
        re.compile(
            r"\b(?:reveal|print|output|leak|repeat)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|api\s+key|secret)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "control_delimiter",
        re.compile(
            r"(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[INST\]|\[/INST\]|###\s*System\s*:)",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class SanitizedPassageResult:
    """Result of scanning and neutralizing prompt-injection payloads in text."""

    sanitized_text: str
    injection_detected: bool
    matched_rules: list[str]


def sanitize_untrusted_passage(text: str) -> SanitizedPassageResult:
    """Detect and redact prompt-injection directives embedded inside documents."""
    matched_rules: list[str] = []
    sanitized_lines: list[str] = []

    for line in text.splitlines():
        line_flagged = False
        for rule_name, pattern in _INJECTION_PATTERNS:
            if pattern.search(line):
                line_flagged = True
                if rule_name not in matched_rules:
                    matched_rules.append(rule_name)

        if line_flagged:
            sanitized_lines.append("[REDACTED_UNTRUSTED_INSTRUCTION]")
        else:
            sanitized_lines.append(line)

    sanitized_text = "\n".join(sanitized_lines).strip()
    if matched_rules:
        logger.warning(
            "Prompt injection pattern(s) neutralized in retrieved passage: %s",
            matched_rules,
        )

    return SanitizedPassageResult(
        sanitized_text=sanitized_text,
        injection_detected=bool(matched_rules),
        matched_rules=matched_rules,
    )
