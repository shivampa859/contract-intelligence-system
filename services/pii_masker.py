"""Lightweight in-memory PII detection, masking, and optional rehydration."""

import re

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    (
        "PHONE",
        re.compile(r"(?:\+\d{1,3}[-.\s]?)?(?:\(\d{2,4}\)[-.\s]?|\b\d{3}[-.\s])\d{3,4}[-.\s]?\d{4}\b"),
    ),
    ("BANK_ACCOUNT", re.compile(r"\b\d{9,18}\b")),
)


def mask_text(text: str, vault: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """Replace detected PII with indexed placeholders like [EMAIL_1] using an in-memory vault."""
    active_vault = vault if vault is not None else {}
    if not text:
        return text, active_vault

    reverse_vault = {original: token for token, original in active_vault.items()}
    counts: dict[str, int] = {}
    for token in active_vault:
        prefix = token.strip("[]").rsplit("_", 1)[0]
        counts[prefix] = counts.get(prefix, 0) + 1

    masked = text
    for label, pattern in _PII_PATTERNS:
        def _replace(match: re.Match[str], pii_label: str = label) -> str:
            raw = match.group(0)
            if raw in reverse_vault:
                return reverse_vault[raw]
            counts[pii_label] = counts.get(pii_label, 0) + 1
            token = f"[{pii_label}_{counts[pii_label]}]"
            active_vault[token] = raw
            reverse_vault[raw] = token
            return token

        masked = pattern.sub(_replace, masked)

    return masked, active_vault


def rehydrate(text: str, vault: dict[str, str]) -> str:
    """Restore masked PII placeholders from an in-memory vault (keep off disk/logs)."""
    if not text or not vault:
        return text
    restored = text
    for token, original in vault.items():
        restored = restored.replace(token, original)
    return restored
