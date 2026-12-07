"""Helpers for loading and redacting API credentials."""

from __future__ import annotations

import os
import re
from typing import Iterable


_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"or-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"key-[A-Za-z0-9_\-]{8,}"),
)


def sanitize_secret(value: str | None) -> str | None:
    """Strip surrounding whitespace/newlines from a secret; keep empty as None."""
    if value is None:
        return None
    cleaned = value.strip().strip("\ufeff")
    return cleaned or None


def load_api_key(
    *,
    preferred_env: str = "OPENROUTER_API_KEY",
    fallback_env: str = "OPENAI_API_KEY",
    explicit: str | None = None,
) -> str | None:
    candidates: Iterable[str | None] = (
        explicit,
        os.environ.get(preferred_env),
        os.environ.get(fallback_env),
    )
    for raw in candidates:
        cleaned = sanitize_secret(raw)
        if cleaned:
            # Keep env vars stripped so later reads are clean.
            if raw is not None and raw != cleaned:
                if os.environ.get(preferred_env) == raw:
                    os.environ[preferred_env] = cleaned
                if os.environ.get(fallback_env) == raw:
                    os.environ[fallback_env] = cleaned
            return cleaned
    return None


def redact_secrets(text: str, extra_secrets: Iterable[str | None] = ()) -> str:
    """Remove credential material from strings that may be logged or raised."""
    redacted = text
    for secret in extra_secrets:
        cleaned = sanitize_secret(secret)
        if cleaned and len(cleaned) >= 8:
            redacted = redacted.replace(cleaned, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted
