"""Load and use the versioned scikit-learn baseline artifacts."""

from dataclasses import dataclass
from pathlib import Path

import joblib

from app.ml.preprocessing import normalize_text

MODEL_ID = "veritext-tfidf-logreg-v1"
ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
VECTORIZER_PATH = ARTIFACT_DIR / "tfidf_vectorizer_v1.joblib"
CLASSIFIER_PATH = ARTIFACT_DIR / "logistic_regression_v1.joblib"


class ModelUnavailableError(RuntimeError):
    """Raised when the user has not trained or installed the baseline artifacts."""


@dataclass
class TextDetector:
    """A fitted TF-IDF vectorizer and binary Logistic Regression classifier."""

    vectorizer: object
    classifier: object

    def predict(self, text: str) -> dict[str, object]:
        """Return a label and signed decision margin, not a probability."""
        features = self.vectorizer.transform([normalize_text(text)])
        predicted_id = int(self.classifier.predict(features)[0])
        decision_margin = float(self.classifier.decision_function(features)[0])
        class_scores = self.classifier.predict_proba(features)[0]
        display_score = float(class_scores[predicted_id])
        explanation = self.explain(text, features)
        return {
            "predicted_label": "ai_generated" if predicted_id == 1 else "human_written",
            "model_id": MODEL_ID,
            "score": decision_margin,
            "score_type": "logistic_regression_decision_margin",
            "score_description": (
                "Signed, uncalibrated decision margin: positive values favor AI-generated; "
                "negative values favor human-written. It is not a probability or confidence."
            ),
            "model_score": {
                "value": display_score,
                "predicted_class": "ai_generated" if predicted_id == 1 else "human_written",
                "method": "logistic_regression_predict_proba",
                "description": (
                    "The fitted Logistic Regression output normalized to a 0-100 display. "
                    "It is not calibrated and does not mean this is the real-world chance of authorship."
                ),
            },
            "explanation": explanation,
        }

    def explain(self, text: str, features: object | None = None, limit: int = 8) -> dict[str, object]:
        """Explain the linear decision margin with the model's learned feature weights."""
        if features is None:
            features = self.vectorizer.transform([normalize_text(text)])
        names = self.vectorizer.get_feature_names_out()
        weights = self.classifier.coef_[0]
        row = features.getrow(0)
        contributions = [
            (str(names[index]), float(value * weights[index]))
            for index, value in zip(row.indices, row.data)
        ]
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        selected = contributions[:limit]
        return {
            "available": True,
            "method": "tfidf_coefficient_contribution",
            "summary": (
                "Each contribution is this text's TF-IDF feature value multiplied by the "
                "fitted Logistic Regression coefficient. Positive values push toward AI-generated; "
                "negative values push toward human-written. If all active features are included, "
                "their contributions sum to the decision margin apart from the intercept; this list "
                "shows only the eight largest contributions by absolute size."
            ),
            "features": [
                {
                    "feature": feature,
                    "contribution": contribution,
                    "direction": "ai_generated" if contribution > 0 else "human_written",
                }
                for feature, contribution in selected
            ],
        }


def load_detector(
    vectorizer_path: Path = VECTORIZER_PATH,
    classifier_path: Path = CLASSIFIER_PATH,
) -> TextDetector:
    """Load both versioned files, with a clear error if training has not run."""
    missing = [path.name for path in (vectorizer_path, classifier_path) if not path.is_file()]
    if missing:
        raise ModelUnavailableError(
            "The baseline model is not trained or its artifacts are missing: " + ", ".join(missing)
        )

    try:
        vectorizer = joblib.load(vectorizer_path)
        classifier = joblib.load(classifier_path)
    except (OSError, ValueError, EOFError) as exc:
        raise ModelUnavailableError("The baseline model artifacts could not be loaded.") from exc

    if list(classifier.classes_) != [0, 1]:
        raise ModelUnavailableError("The baseline model must use class 0/1 in the documented order.")
    return TextDetector(vectorizer=vectorizer, classifier=classifier)
