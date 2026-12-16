"""Small, deterministic text cleanup shared by training and prediction."""

import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace without changing the words or case."""
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", normalized).strip()
