"""Load the independently trained multi-generator binary and source models."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import joblib

from app.ml.preprocessing import normalize_text
from app.ml.model import ModelUnavailableError

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "multigenerator_v3" / "final"
SUPPORTED_SOURCE_LABELS = ("GPT-3.5-Turbo", "GPT-4o", "Gemini-1.5-Pro", "Llama-3-70B-Instruct")


@dataclass
class MultiGeneratorDetector:
    """One fitted binary detector and the separate fitted source estimator."""

    vectorizer: object
    classifier: object
    source_vectorizer: object
    source_classifier: object
    detector_kind: str
    source_threshold: float

    @property
    def model_id(self) -> str:
        return {
            "logistic": "veritext-multigen-tfidf-logreg-v3",
            "svm": "veritext-multigen-tfidf-svm-v3",
            "transformer": "veritext-multigen-distilbert-v3",
        }[self.detector_kind]

    def predict(self, text: str) -> dict[str, object]:
        """Return one actual binary prediction plus separate source estimates."""
        if self.detector_kind == "transformer":
            predicted_id, margin, display_score = self._predict_transformer(text)
            display_method = "transformer_softmax"
        else:
            features = self.vectorizer.transform([normalize_text(text)])
            predicted_id = int(self.classifier.predict(features)[0])
            margin = float(self.classifier.decision_function(features)[0])
            if self.detector_kind == "logistic":
                probabilities = self.classifier.predict_proba(features)[0]
                display_score = float(probabilities[predicted_id])
                display_method = "logistic_regression_predict_proba"
            else:
                predicted_class_margin = margin if predicted_id == 1 else -margin
                display_score = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, predicted_class_margin))))
                display_method = "linear_svc_sigmoid_for_display"

        label = "ai_generated" if predicted_id == 1 else "human_written"
        return {
            "predicted_label": label,
            "model_id": self.model_id,
            "score": margin,
            "score_type": {
                "logistic": "logistic_regression_decision_margin",
                "svm": "linear_svm_decision_margin",
                "transformer": "transformer_logit_margin",
            }[self.detector_kind],
            "score_description": (
                "Positive values favor AI-generated and negative values favor human-written. "
                "This uncalibrated model margin is not a probability or certainty."
            ),
            "model_score": {
                "value": display_score,
                "predicted_class": label,
                "method": display_method,
                "description": (
                    "Uncalibrated model output shown on a 0-100 scale. It is not a calibrated "
                    "probability or the real-world chance of authorship."
                ),
            },
            "explanation": self._explain(text),
            "source_analysis": self._estimate_source(text, predicted_id),
        }

    def _predict_transformer(self, text: str) -> tuple[int, float, float]:
        import torch

        encoded = self.tokenizer(
            normalize_text(text), return_tensors="pt", truncation=True, max_length=256
        )
        encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        self.model.eval()
        with torch.inference_mode():
            logits = self.model(**encoded).logits[0]
            probabilities = torch.softmax(logits, dim=0)
            predicted_id = int(torch.argmax(logits).item())
            margin = float((logits[1] - logits[0]).cpu().item())
            display_score = float(probabilities[predicted_id].cpu().item())
        return predicted_id, margin, display_score

    def _explain(self, text: str, limit: int = 8) -> dict[str, object]:
        if self.detector_kind == "transformer":
            return {"available": False, "method": "unavailable", "summary": "No tested attribution method is attached to this new checkpoint.", "features": []}
        features = self.vectorizer.transform([normalize_text(text)])
        names = self.vectorizer.get_feature_names_out()
        row = features.getrow(0)
        coefficients = self.classifier.coef_[0]
        contributions = [
            (str(names[index]), float(value * coefficients[index]))
            for index, value in zip(row.indices, row.data)
        ]
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        return {
            "available": True,
            "method": "tfidf_coefficient_contribution",
            "summary": (
                "Each value is this text's TF-IDF feature multiplied by the fitted Logistic Regression "
                "or Linear SVM coefficient. Positive values push toward AI-generated; negative values "
                "push toward human-written. These are model influences, not proof of authorship."
            ),
            "features": [
                {"feature": feature, "contribution": value,
                 "direction": "ai_generated" if value > 0 else "human_written"}
                for feature, value in contributions[:limit]
            ],
        }

    def _estimate_source(self, text: str, binary_prediction: int) -> dict[str, object]:
        if binary_prediction == 0:
            return {
                "available": True,
                "status": "available",
                "most_likely_source": "Unknown",
                "estimated_scores": [],
                "supported_categories": list(SUPPORTED_SOURCE_LABELS),
                "message": "Source estimation is shown only for AI-generated predictions. It is a separate, uncalibrated estimate among four historical source labels.",
            }
        features = self.source_vectorizer.transform([normalize_text(text)])
        scores = self.source_classifier.predict_proba(features)[0]
        best_index = int(scores.argmax())
        best_source = str(self.source_classifier.classes_[best_index])
        if float(scores[best_index]) < self.source_threshold:
            best_source = "Unknown"
        return {
            "available": True,
            "status": "available",
            "most_likely_source": best_source,
            "estimated_scores": [
                {"category": str(category), "score": float(score), "score_note": "Uncalibrated model output; not a probability of authorship."}
                for category, score in zip(self.source_classifier.classes_, scores)
            ],
            "supported_categories": list(SUPPORTED_SOURCE_LABELS),
            "message": (
                f"This estimate compares only four historical labels. Scores below the validation-selected "
                f"abstention cutoff ({self.source_threshold:.3f}) are reported as Unknown. An unsupported "
                "generator can still resemble a known class, so this is not proof of source identity."
            ),
        }


def load_multigenerator_detector(detector_kind: str) -> MultiGeneratorDetector:
    """Load versioned multi-generator artifacts or raise a clear API error."""
    classical_dir = ARTIFACT_DIR / "classical"
    if detector_kind in {"logistic", "svm"}:
        vectorizer_path = classical_dir / "tfidf_vectorizer.joblib"
        classifier_path = classical_dir / ("logistic_regression.joblib" if detector_kind == "logistic" else "linear_svm.joblib")
        try:
            vectorizer = joblib.load(vectorizer_path)
            classifier = joblib.load(classifier_path)
        except (OSError, ValueError, EOFError) as exc:
            raise ModelUnavailableError("The multi-generator TF-IDF model artifacts are missing or unreadable.") from exc
    elif detector_kind == "transformer":
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ModelUnavailableError("Install the optional transformer dependencies to use this model.") from exc
        model_dir = ARTIFACT_DIR / "distilbert"
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
            if tokenizer.vocab_size != model.config.vocab_size or model.config.num_labels != 2:
                raise ValueError("Tokenizer and classifier configurations do not match.")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ModelUnavailableError("The multi-generator DistilBERT artifact is missing or incompatible.") from exc
        vectorizer = None
        classifier = None
    else:
        raise ValueError(f"Unsupported multi-generator detector: {detector_kind}")

    source_dir = ARTIFACT_DIR / "source_estimator"
    try:
        source_vectorizer = joblib.load(source_dir / "tfidf_vectorizer.joblib")
        source_classifier = joblib.load(source_dir / "logistic_regression.joblib")
        threshold_data = json.loads((source_dir / "abstention.json").read_text(encoding="utf-8"))
        source_threshold = float(threshold_data["threshold"])
        if not 0 <= source_threshold <= 1:
            raise ValueError("Source abstention threshold must be between zero and one.")
    except (OSError, ValueError, EOFError, KeyError, TypeError) as exc:
        raise ModelUnavailableError("The separate multi-generator source-estimation artifacts are missing or unreadable.") from exc

    detector = MultiGeneratorDetector(
        vectorizer=vectorizer,
        classifier=classifier,
        source_vectorizer=source_vectorizer,
        source_classifier=source_classifier,
        detector_kind=detector_kind,
        source_threshold=source_threshold,
    )
    if detector_kind == "transformer":
        detector.tokenizer = tokenizer
        detector.model = model
        detector.device = device
    return detector
