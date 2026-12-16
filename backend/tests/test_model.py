"""Local unit tests for preprocessing, artifact loading, and predictions."""

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app.ml.model import ModelUnavailableError, load_detector
from app.ml.preprocessing import normalize_text


def test_normalize_text_cleans_unicode_and_whitespace() -> None:
    assert normalize_text("  Cafe\u0301\n\ttext  ") == "Café text"


def test_model_loader_and_prediction(tmp_path) -> None:
    texts = [
        "I remember walking home in the rain yesterday.",
        "My neighbor told me this story last summer.",
        "This generated explanation provides a structured overview.",
        "In conclusion, this generated answer presents several points.",
    ]
    labels = [0, 0, 1, 1]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(random_state=42).fit(matrix, labels)
    vectorizer_file = tmp_path / "vectorizer.joblib"
    classifier_file = tmp_path / "classifier.joblib"
    joblib.dump(vectorizer, vectorizer_file)
    joblib.dump(classifier, classifier_file)

    detector = load_detector(vectorizer_file, classifier_file)
    result = detector.predict("My neighbor told me the story yesterday.")

    assert result["predicted_label"] in {"human_written", "ai_generated"}
    assert result["model_id"] == "veritext-tfidf-logreg-v1"
    assert isinstance(result["score"], float)
    assert result["score_type"] == "logistic_regression_decision_margin"
    assert 0.0 <= result["model_score"]["value"] <= 1.0
    assert result["model_score"]["method"] == "logistic_regression_predict_proba"
    assert "not calibrated" in result["model_score"]["description"]
    explanation = result["explanation"]
    assert explanation["available"] is True
    assert explanation["method"] == "tfidf_coefficient_contribution"
    assert explanation["features"]
    assert {item["direction"] for item in explanation["features"]} <= {
        "human_written", "ai_generated"
    }


def test_baseline_feature_contributions_sum_to_margin_without_intercept() -> None:
    texts = ["human voices tell personal stories", "generated text presents structured points"]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(random_state=42).fit(matrix, [0, 1])
    from app.ml.model import TextDetector

    detector = TextDetector(vectorizer=vectorizer, classifier=classifier)
    text = texts[1]
    features = vectorizer.transform([text])
    explanation = detector.explain(text, features, limit=100)
    contribution_sum = sum(item["contribution"] for item in explanation["features"])
    margin_without_intercept = float(classifier.decision_function(features)[0] - classifier.intercept_[0])

    assert contribution_sum == pytest.approx(margin_without_intercept)
    assert all(item["contribution"] > 0 for item in explanation["features"])


def test_model_loader_explains_missing_artifacts(tmp_path) -> None:
    with pytest.raises(ModelUnavailableError, match="missing"):
        load_detector(tmp_path / "missing-vectorizer.joblib", tmp_path / "missing-classifier.joblib")
