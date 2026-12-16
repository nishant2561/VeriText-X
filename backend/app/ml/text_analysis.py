"""Small, transparent text statistics for the dashboard."""

from collections import Counter
import re

WORD_PATTERN = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
SENTENCE_SPLIT = re.compile(r"""(?<=[.!?])(?:["')\]]*)\s+|\r?\n+""")


def analyze_text(text: str) -> dict[str, object]:
    """Count basic text features and exact repeated three-to-five-word phrases."""
    stripped = text.strip()
    if not stripped:
        return {
            "word_count": 0,
            "character_count": len(text),
            "sentence_count": 0,
            "average_sentence_length": 0.0,
            "paragraph_count": 0,
            "repeated_phrases": [],
        }
    sentence_segments = [part for part in SENTENCE_SPLIT.split(stripped) if part.strip()]
    word_count = len(WORD_PATTERN.findall(stripped))
    sentence_count = max(1, len(sentence_segments))
    phrase_counts: Counter[tuple[str, ...]] = Counter()
    for sentence in sentence_segments:
        words = [word.casefold() for word in WORD_PATTERN.findall(sentence)]
        for size in range(3, 6):
            phrase_counts.update(tuple(words[index:index + size]) for index in range(len(words) - size + 1))
    repeated_phrases = [
        {"phrase": " ".join(phrase), "count": count}
        for phrase, count in sorted(
            ((phrase, count) for phrase, count in phrase_counts.items() if count > 1),
            key=lambda item: (-item[1], -len(item[0]), item[0]),
        )[:8]
    ]
    paragraphs = [part for part in re.split(r"(?:\r?\n){2,}", stripped) if part.strip()]
    return {
        "word_count": word_count,
        "character_count": len(text),
        "sentence_count": sentence_count,
        "average_sentence_length": round(word_count / sentence_count, 2),
        "paragraph_count": len(paragraphs),
        "repeated_phrases": repeated_phrases,
    }
