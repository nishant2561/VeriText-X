"""Honest source-analysis status; no multi-class source model exists yet."""

SOURCE_ANALYSIS_UNAVAILABLE = {
    "available": False,
    "status": "unsupported",
    "most_likely_source": "Unknown",
    "estimated_scores": [],
    "supported_categories": [],
    "message": (
        "VeriText-X has no trained and evaluated AI-source classifier. "
        "The binary Human vs AI prediction does not identify which generator wrote the text."
    ),
}


def source_analysis_status() -> dict[str, object]:
    """Return a fresh response object with no fabricated source scores."""
    return {
        **SOURCE_ANALYSIS_UNAVAILABLE,
        "estimated_scores": [],
        "supported_categories": [],
    }
