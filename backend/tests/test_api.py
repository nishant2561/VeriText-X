"""API behavior tests use tiny local artifacts and never download the dataset."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.model import ModelUnavailableError, TextDetector
from app.api import routes



client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "VeriText-X API"}


@pytest.mark.parametrize("origin", ["http://localhost:5173", "http://127.0.0.1:5174"])
def test_local_vite_origins_are_allowed(origin: str) -> None:
    response = client.options(
        "/api/v1/detect",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_detection_rejects_empty_text() -> None:
    response = client.post("/api/v1/detect", json={"text": "   "})

    assert response.status_code == 422


def test_detection_rejects_text_over_limit() -> None:
    response = client.post("/api/v1/detect", json={"text": "a" * 10_001})

    assert response.status_code == 422


def test_detection_returns_real_prediction_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    class SmallDetector:
        def predict(self, text: str) -> dict[str, str | float]:
            assert text == "A sample passage."
            return {
                "predicted_label": "human_written",
                "model_id": "veritext-tfidf-logreg-v1",
                "score": -0.42,
                "score_type": "logistic_regression_decision_margin",
                "score_description": "Signed, uncalibrated decision margin; not a probability.",
                "model_score": {
                    "value": 0.603,
                    "predicted_class": "human_written",
                    "method": "logistic_regression_predict_proba",
                    "description": "Uncalibrated model output.",
                },
                "explanation": {
                    "available": True,
                    "method": "tfidf_coefficient_contribution",
                    "summary": "Test explanation.",
                    "features": [],
                },
            }

    monkeypatch.setattr(routes, "_detector", lambda model_name: SmallDetector())
    response = client.post("/api/v1/detect", json={"text": "A sample passage.", "model": "baseline"})

    assert response.status_code == 200
    assert response.json()["predicted_label"] == "human_written"
    assert response.json()["model_id"] == "veritext-tfidf-logreg-v1"
    assert response.json()["score"] == -0.42
    assert response.json()["score_type"] == "logistic_regression_decision_margin"
    assert response.json()["explanation"]["available"] is True


def test_prediction_survives_unavailable_explanation(monkeypatch: pytest.MonkeyPatch) -> None:
    class DetectorWithUnavailableExplanation:
        def predict(self, _text: str) -> dict[str, object]:
            return {
                "predicted_label": "human_written",
                "model_id": "veritext-distilbert-v2",
                "score": -0.3,
                "score_type": "transformer_logit_margin",
                "score_description": "Raw margin; not a probability or confidence.",
                "model_score": {
                    "value": 0.574,
                    "predicted_class": "human_written",
                    "method": "transformer_softmax",
                    "description": "Uncalibrated model output.",
                },
                "explanation": {
                    "available": False,
                    "method": "integrated_gradients",
                    "summary": "Attribution could not run.",
                    "features": [],
                },
            }

    monkeypatch.setattr(routes, "_detector", lambda _model: DetectorWithUnavailableExplanation())
    response = client.post(
        "/api/v1/detect", json={"text": "A sample passage.", "model": "transformer"}
    )

    assert response.status_code == 200
    assert response.json()["predicted_label"] == "human_written"
    assert response.json()["explanation"]["available"] is False


def test_detection_reports_missing_model_as_503(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_model() -> TextDetector:
        raise ModelUnavailableError("model artifacts missing")

    monkeypatch.setattr(routes, "_detector", lambda model_name: missing_model())
    response = client.post("/api/v1/detect", json={"text": "Valid text.", "model": "transformer"})

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "model_unavailable"


def test_metrics_endpoint_returns_measured_report() -> None:
    response = client.get("/api/v1/metrics")

    assert response.status_code == 200
    assert response.json()["model_id"] == "veritext-tfidf-logreg-v1"
    assert response.json()["test_metrics"]["accuracy"] > 0


def test_comparison_is_unavailable_until_transformer_is_evaluated(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(routes, "COMPARISON_PATH", tmp_path / "not_yet_evaluated.json")
    response = client.get("/api/v1/comparison")

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "comparison_unavailable"


def test_invalid_model_choice_is_rejected() -> None:
    response = client.post("/api/v1/detect", json={"text": "Valid text.", "model": "unknown"})

    assert response.status_code == 422


def test_final_model_api_returns_raw_score_and_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    class FinalModelStub:
        def predict(self, _text: str) -> dict[str, object]:
            return {
                "predicted_label": "human_written",
                "model_id": "veritext-l2r-v3-final-distilbert-v1",
                "score": 2.1,
                "score_type": "transformer_logit_margin",
                "score_description": "Uncalibrated raw score, not a probability.",
                "threshold": 3.1534008979797363,
                "limitations": ["Unseen generator performance is not established."],
                "model_score": {"value": None, "predicted_class": "human_written", "method": "not_applicable", "description": "No probability provided."},
                "explanation": {"available": False, "method": "integrated_gradients", "summary": "Unavailable", "features": []},
                "source_analysis": {"available": False, "status": "unsupported", "most_likely_source": "Unknown", "estimated_scores": [], "supported_categories": [], "message": "Source not identified."},
            }

    monkeypatch.setattr(routes, "_detector", lambda _model: FinalModelStub())
    response = client.post("/api/v1/detect", json={"text": "short sample", "model": "final_distilbert"})
    assert response.status_code == 200
    body = response.json()
    assert body["score"] == pytest.approx(2.1)
    assert body["threshold"] == pytest.approx(3.1534008979797363)
    assert body["model_score"]["value"] is None
    assert body["source_analysis"]["status"] == "unsupported"


def test_final_model_research_report_is_available() -> None:
    response = client.get("/api/v1/final-model")
    assert response.status_code == 200
    assert response.json()["experiment_id"] == "veritext-l2r-v3-final-distilbert-v1"


def test_final_model_inference_error_returns_clear_server_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class BrokenDetector:
        def predict(self, _text: str) -> dict[str, object]:
            raise RuntimeError("internal details should not be sent to the client")

    monkeypatch.setattr(routes, "_detector", lambda _model: BrokenDetector())
    response = client.post("/api/v1/detect", json={"text": "A valid passage", "model": "final_distilbert"})
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "inference_failed"
    assert "internal details" not in response.text



def test_detection_reports_source_estimation_as_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    class SmallDetector:
        def predict(self, _text: str) -> dict[str, object]:
            return {
                "predicted_label": "ai_generated",
                "model_id": "veritext-tfidf-logreg-v1",
                "score": 0.5,
                "score_type": "logistic_regression_decision_margin",
                "score_description": "Uncalibrated margin.",
                "model_score": {
                    "value": 0.62,
                    "predicted_class": "ai_generated",
                    "method": "logistic_regression_predict_proba",
                    "description": "Not calibrated.",
                },
                "explanation": {"available": True, "method": "test", "summary": "test", "features": []},
            }

    monkeypatch.setattr(routes, "_detector", lambda _model: SmallDetector())
    response = client.post("/api/v1/detect", json={"text": "A sample passage.", "model": "baseline"})
    assert response.status_code == 200
    body = response.json()
    assert body["source_analysis"]["status"] == "unsupported"
    assert body["source_analysis"]["most_likely_source"] == "Unknown"
    assert body["source_analysis"]["estimated_scores"] == []
    assert body["text_analysis"]["word_count"] == 3
    assert body["text_analysis"]["sentence_count"] == 1
    assert body["model_score"]["value"] == pytest.approx(0.62)


def test_dataset_endpoint_reports_actual_splits_and_unsupported_sources() -> None:
    response = client.get("/api/v1/dataset")
    assert response.status_code == 200
    body = response.json()
    assert body["dataset_name"] == "AH&AITD v1, Figshare article 29144348"
    assert body["split_counts"] == {"train": 7863, "validation": 1389, "test": 1802}
    assert body["held_out_ai_source"] == "gpt-4"
    categories = {item["category"]: item for item in body["source_categories"]}
    assert categories["ChatGPT / OpenAI GPT"]["represented_in_dataset"] is True
    assert categories["ChatGPT / OpenAI GPT"]["prediction_supported"] is False
    assert categories["Google Gemini"]["represented_in_dataset"] is False
    assert all(item["prediction_supported"] is False for item in categories.values())
