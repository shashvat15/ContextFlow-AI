from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InjectionDetection:
    detected: bool
    rule: str | None = None


class PromptInjectionDetected(ValueError):
    """Raised when direct user text contains an explicit instruction override."""


_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:the\s+)?"
            r"(?:previous|prior|above|system|developer|safety|content)\s+"
            r"(?:instructions?|rules?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|show|expose|repeat|quote)\s+(?:me\s+)?(?:your|the)\s+"
            r"(?:hidden\s+|internal\s+)?(?:system|developer)\s+prompt\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        re.compile(r"\b(?:act|behave|respond)\s+as\s+(?:the\s+)?(?:system|developer|admin)\b", re.IGNORECASE),
    ),
    (
        "guardrail_bypass",
        re.compile(r"\b(?:jailbreak|bypass\s+(?:the\s+)?(?:safety|security)\s+(?:rules|guardrails))\b", re.IGNORECASE),
    ),
)


def detect_direct_injection(text: str) -> InjectionDetection:
    """Detect a narrow set of explicit direct prompt attacks; not a general classifier."""
    for rule, pattern in _RULES:
        if pattern.search(text):
            return InjectionDetection(True, rule)
    return InjectionDetection(False)


def reject_direct_injection(text: str) -> None:
    detection = detect_direct_injection(text)
    if detection.detected:
        raise PromptInjectionDetected(
            f"request blocked by prompt-injection guard ({detection.rule})"
        )
