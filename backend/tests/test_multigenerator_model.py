"""Fast local checks for the multi-generator models; no network downloads."""

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from app.api import routes
from app.ml.multigenerator_model import MultiGeneratorDetector, load_multigenerator_detector
from app.ml.model import ModelUnavailableError
from app.main import app
from fastapi.testclient import TestClient


client = TestClient(app)


def fitted_models():
    texts = [
        "human memoir personal story", "human diary personal experience",
        "generated structured formal answer", "generated polished formal passage",
    ]
    labels = [0, 0, 1, 1]
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(random_state=42).fit(matrix, labels)
    source_texts = [
        "gpt generated formal answer", "gpt polished passage",
        "gemini structured formal answer", "gemini polished passage",
        "llama generated formal response", "llama structured passage",
        "gpt4o formal answer", "gpt4o polished response",
    ]
    source_labels = ["GPT-3.5-Turbo"] * 2 + ["Gemini-1.5-Pro"] * 2 + [
        "Llama-3-70B-Instruct"
    ] * 2 + ["GPT-4o"] * 2
    source_vectorizer = TfidfVectorizer()
    source_matrix = source_vectorizer.fit_transform(source_texts)
    source_classifier = LogisticRegression(random_state=42).fit(source_matrix, source_labels)
    return vectorizer, classifier, source_vectorizer, source_classifier


def test_local_multigenerator_logistic_prediction_has_real_features():
    vectorizer, classifier, source_vectorizer, source_classifier = fitted_models()
    detector = MultiGeneratorDetector(vectorizer, classifier, source_vectorizer, source_classifier, "logistic", 0.0)

    result = detector.predict("generated polished formal passage")

    assert result["predicted_label"] in {"human_written", "ai_generated"}
    assert result["model_id"] == "veritext-multigen-tfidf-logreg-v3"
    assert result["model_score"]["method"] == "logistic_regression_predict_proba"
    assert result["explanation"]["method"] == "tfidf_coefficient_contribution"
    assert result["explanation"]["features"]
    assert result["source_analysis"]["status"] == "available"


def test_local_multigenerator_svm_score_is_bounded_for_display():
    vectorizer, _, source_vectorizer, source_classifier = fitted_models()
    matrix = vectorizer.transform([
        "human memoir personal story", "human diary personal experience",
        "generated structured formal answer", "generated polished formal passage",
    ])
    classifier = LinearSVC(random_state=42).fit(matrix, [0, 0, 1, 1])
    detector = MultiGeneratorDetector(vectorizer, classifier, source_vectorizer, source_classifier, "svm", 0.0)

    result = detector.predict("generated structured formal answer")

    assert 0 <= result["model_score"]["value"] <= 1
    assert result["model_score"]["method"] == "linear_svc_sigmoid_for_display"
    assert "not a calibrated probability" in result["model_score"]["description"]
    human_result = detector.predict("human memoir personal story")
    assert human_result["predicted_label"] == "human_written"
    assert human_result["model_score"]["value"] >= 0.5


def test_loader_uses_local_artifacts_and_reports_missing_files(monkeypatch, tmp_path):
    monkeypatch.setattr("app.ml.multigenerator_model.ARTIFACT_DIR", tmp_path)
    vectorizer, classifier, source_vectorizer, source_classifier = fitted_models()
    model_dir = tmp_path / "classical"
    source_dir = tmp_path / "source_estimator"
    model_dir.mkdir()
    source_dir.mkdir()
    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")
    joblib.dump(classifier, model_dir / "logistic_regression.joblib")
    joblib.dump(source_vectorizer, source_dir / "tfidf_vectorizer.joblib")
    joblib.dump(source_classifier, source_dir / "logistic_regression.joblib")
    (source_dir / "abstention.json").write_text('{"threshold":0.0}', encoding="utf-8")

    assert load_multigenerator_detector("logistic").predict("generated formal answer")["predicted_label"]
    with pytest.raises(ModelUnavailableError):
        load_multigenerator_detector("svm")


def test_source_estimator_can_abstain_as_unknown():
    vectorizer, classifier, source_vectorizer, source_classifier = fitted_models()
    detector = MultiGeneratorDetector(vectorizer, classifier, source_vectorizer, source_classifier, "logistic", 0.999999)

    result = detector.predict("generated polished formal answer")

    assert result["source_analysis"]["most_likely_source"] == "Unknown"


def test_api_selects_multi_generator_detector(monkeypatch):
    class SmallDetector:
        def predict(self, _text):
            return {
                "predicted_label": "ai_generated", "model_id": "veritext-multigen-test",
                "score": 0.8, "score_type": "logistic_regression_decision_margin",
                "score_description": "Uncalibrated margin; not a probability.",
                "model_score": {"value": 0.7, "predicted_class": "ai_generated",
                                "method": "logistic_regression_predict_proba", "description": "Uncalibrated."},
                "explanation": {"available": False, "method": "unavailable", "summary": "Test", "features": []},
                "source_analysis": {"available": True, "status": "available", "most_likely_source": "Unknown",
                                    "estimated_scores": [], "supported_categories": [], "message": "Test."},
            }

    monkeypatch.setattr(routes, "_detector", lambda model_name: SmallDetector())
    response = client.post("/api/v1/detect", json={"text": "A valid test passage", "model": "multigen_logistic"})
    assert response.status_code == 200
    assert response.json()["model_id"] == "veritext-multigen-test"
    assert response.json()["source_analysis"]["most_likely_source"] == "Unknown"


def test_multigenerator_report_endpoint_serves_saved_experiment(monkeypatch, tmp_path):
    report = tmp_path / "metrics.json"
    report.write_text('{"experiment_id":"test-experiment"}', encoding="utf-8")
    monkeypatch.setattr(routes, "MULTIGENERATOR_REPORT_PATH", report)

    response = client.get("/api/v1/multigenerator")

    assert response.status_code == 200
    assert response.json()["experiment_id"] == "test-experiment"
