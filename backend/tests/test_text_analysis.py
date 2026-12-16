"""Tests for transparent, deterministic text summary calculations."""

from app.ml.text_analysis import analyze_text


def test_text_analysis_counts_words_sentences_paragraphs_and_repeats() -> None:
    text = "The very same phrase appears. The very same phrase returns.\n\nA final thought."
    result = analyze_text(text)
    assert result["word_count"] == 13
    assert result["character_count"] == len(text)
    assert result["sentence_count"] == 3
    assert result["paragraph_count"] == 2
    assert result["average_sentence_length"] == round(13 / 3, 2)
    assert {item["phrase"] for item in result["repeated_phrases"]} >= {"the very same phrase"}


def test_text_analysis_handles_empty_and_whitespace_text() -> None:
    result = analyze_text("  \n")
    assert result["word_count"] == 0
    assert result["sentence_count"] == 0
    assert result["paragraph_count"] == 0
    assert result["repeated_phrases"] == []
