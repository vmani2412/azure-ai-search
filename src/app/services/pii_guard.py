"""PII redaction and secret-blocking guard for document ingestion pipelines."""

import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


class SensitiveSecretError(Exception):
    """Raised when high-risk credentials or secrets are detected in uploaded content."""

    def __init__(self, categories: list[str]) -> None:
        self.categories = sorted(set(categories))
        super().__init__(
            f"Upload blocked: detected sensitive secret(s): {', '.join(self.categories)}"
        )


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total_redacted(self) -> int:
        return sum(self.counts.values())


# High-risk secrets that should block ingestion by default
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("AZURE_CONN_STRING", re.compile(r"AccountKey=[A-Za-z0-9+/=]{20,}")),
    ("OPENAI_API_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "JWT_TOKEN",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
]

# PII patterns that are automatically masked before indexing
_PII_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "EMAIL",
        "[REDACTED_EMAIL]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "SSN",
        "[REDACTED_SSN]",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "CREDIT_CARD",
        "[REDACTED_CREDIT_CARD]",
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    ),
    (
        "PAN",
        "[REDACTED_PAN]",
        re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    ),
    (
        "AADHAAR",
        "[REDACTED_AADHAAR]",
        re.compile(r"\b[2-9]\d{3}[ -]\d{4}[ -]\d{4}\b"),
    ),
    (
        "PHONE",
        "[REDACTED_PHONE]",
        re.compile(
            r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\w)"
        ),
    ),
    (
        "IP_ADDRESS",
        "[REDACTED_IP]",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"),
    ),
]

_SENSITIVE_JSON_KEYS = {
    "email",
    "revieweremail",
    "phone",
    "phonenumber",
    "mobile",
    "password",
    "passwd",
    "secret",
    "apikey",
    "api_key",
    "ssn",
    "aadhaar",
    "pan",
    "creditcard",
    "credit_card",
    "cardnumber",
    "card_number",
    "token",
    "authorization",
}


def _passes_luhn(digits: str) -> bool:
    """Validate candidate credit card numbers using Luhn's algorithm to avoid false positives."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_text(text: str, *, block_secrets: bool = True) -> RedactionResult:
    """Block high-risk secrets (optional) and redact PII patterns from text."""
    if not text:
        return RedactionResult(text=text)

    found_secrets: list[str] = []
    out = text
    counts: dict[str, int] = {}

    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(out):
            found_secrets.append(label)
            if not block_secrets:
                out, n = pattern.subn(f"[REDACTED_{label}]", out)
                if n:
                    counts[label] = counts.get(label, 0) + n

    if found_secrets and block_secrets:
        log.warning("sensitive_secret_blocked", extra={"ctx": {"categories": found_secrets}})
        raise SensitiveSecretError(found_secrets)

    for label, placeholder, pattern in _PII_PATTERNS:
        if label == "CREDIT_CARD":
            cc_hits = 0

            def _replace_cc(match: re.Match[str], ph: str = placeholder) -> str:
                nonlocal cc_hits
                digits = re.sub(r"\D", "", match.group(0))
                if _passes_luhn(digits):
                    cc_hits += 1
                    return ph
                return match.group(0)

            out = pattern.sub(_replace_cc, out)
            if cc_hits:
                counts[label] = counts.get(label, 0) + cc_hits
        else:
            out, n = pattern.subn(placeholder, out)
            if n:
                counts[label] = counts.get(label, 0) + n

    if counts:
        log.info("pii_redacted", extra={"ctx": {"counts": counts}})
    return RedactionResult(text=out, counts=counts)


def sanitize_json_obj(obj: Any, *, block_secrets: bool = True) -> Any:
    """Recursively strip/redact sensitive JSON keys and PII in string values."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            norm_key = str(k).lower().replace("-", "_")
            if norm_key in _SENSITIVE_JSON_KEYS:
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = sanitize_json_obj(v, block_secrets=block_secrets)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_json_obj(item, block_secrets=block_secrets) for item in obj]
    if isinstance(obj, str):
        return redact_text(obj, block_secrets=block_secrets).text
    return obj
