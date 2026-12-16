"""Choose an Unknown-source cutoff on validation rows and measure it on test rows."""

import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "processed" / "multigenerator_l2r_v3"
ARTIFACT_DIR = ROOT / "backend" / "artifacts" / "multigenerator_v3"
SOURCE_DIR = ARTIFACT_DIR / "final" / "source_estimator"
REPORT_PATH = ARTIFACT_DIR / "metrics.json"
TARGET_ACCURACY = 0.85
SEED = 42


def read_rows(split: str) -> list[dict[str, str]]:
    with (DATA_DIR / f"{split}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def choose_threshold(probabilities: np.ndarray, actual: list[str]) -> tuple[float, float, float]:
    """Keep the most validation examples while reaching the target accepted accuracy."""
    top_indices = probabilities.argmax(axis=1)
    top_scores = probabilities.max(axis=1)
    classes = list(joblib.load(SOURCE_DIR / "logistic_regression.joblib").classes_)
    correct = np.asarray([classes[index] for index in top_indices]) == np.asarray(actual)
    accepted_options = []
    for threshold in sorted(set(float(score) for score in top_scores)):
        accepted = top_scores >= threshold
        coverage = float(accepted.mean())
        accuracy = float(correct[accepted].mean())
        if accuracy >= TARGET_ACCURACY:
            accepted_options.append((coverage, -threshold, threshold, accuracy))
    if not accepted_options:
        return 1.0, 0.0, 0.0
    coverage, _, threshold, accuracy = max(accepted_options)
    return threshold, coverage, accuracy


def main() -> None:
    if not REPORT_PATH.is_file():
        raise SystemExit("Train and evaluate the v3 models before choosing a source cutoff.")

    vectorizer = joblib.load(SOURCE_DIR / "tfidf_vectorizer.joblib")
    classifier = joblib.load(SOURCE_DIR / "logistic_regression.joblib")
    validation = [row for row in read_rows("validation") if row["label"] == "1"]
    validation_matrix = vectorizer.transform([row["text"] for row in validation])
    validation_probabilities = classifier.predict_proba(validation_matrix)
    validation_labels = [row["source"] for row in validation]
    threshold, validation_coverage, validation_accuracy = choose_threshold(
        validation_probabilities, validation_labels
    )
    calibration = {
        "threshold": threshold,
        "threshold_basis": "raw maximum Logistic Regression class score; not a calibrated probability",
        "selection_split": "validation AI rows only",
        "target_accepted_accuracy": TARGET_ACCURACY,
        "validation_accepted_accuracy": validation_accuracy,
        "validation_coverage": validation_coverage,
        "validation_sample_count": len(validation),
        "seed": SEED,
        "test_used_for_threshold_selection": False,
    }
    (SOURCE_DIR / "abstention.json").write_text(
        json.dumps(calibration, indent=2) + "\n", encoding="utf-8"
    )

    # The held-out test is first read here, after the threshold has been selected.
    test = [row for row in read_rows("test") if row["label"] == "1"]
    test_matrix = vectorizer.transform([row["text"] for row in test])
    test_probabilities = classifier.predict_proba(test_matrix)
    classes = list(classifier.classes_)
    predicted_indices = test_probabilities.argmax(axis=1)
    top_predictions = [classes[index] for index in predicted_indices]
    top_scores = test_probabilities.max(axis=1)
    accepted = top_scores >= threshold
    predictions = [label if keep else "Unknown" for label, keep in zip(top_predictions, accepted)]
    actual = [row["source"] for row in test]
    labels = classes + ["Unknown"]
    source_report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    source_metrics = source_report["models"]["final_models_same_test_rows"]["source_estimator"]
    source_metrics["unabstained_accuracy"] = float(accuracy_score(actual, top_predictions))
    source_metrics["selective_accuracy"] = (
        float(accuracy_score(np.asarray(actual)[accepted], np.asarray(top_predictions)[accepted]))
        if accepted.any() else None
    )
    source_metrics["coverage"] = float(accepted.mean())
    source_metrics["coverage_adjusted_accuracy"] = float(accuracy_score(actual, predictions))
    source_metrics["abstained_sample_count"] = int((~accepted).sum())
    source_metrics["abstention_confusion_matrix"] = confusion_matrix(
        actual, predictions, labels=labels
    ).tolist()
    source_metrics["abstention_labels"] = labels
    source_metrics["abstention_selection"] = calibration
    source_metrics["test_source_rows"] = len(test)
    source_metrics["test_csv_sha256"] = hashlib.sha256(
        (DATA_DIR / "test.csv").read_bytes()
    ).hexdigest()
    source_report["source_estimator_abstention"] = calibration
    REPORT_PATH.write_text(
        json.dumps(source_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"calibration": calibration, "test_source_metrics": {
        "unabstained_accuracy": source_metrics["unabstained_accuracy"],
        "selective_accuracy": source_metrics["selective_accuracy"],
        "coverage": source_metrics["coverage"],
        "coverage_adjusted_accuracy": source_metrics["coverage_adjusted_accuracy"],
        "confusion_matrix": source_metrics["abstention_confusion_matrix"],
    }}, indent=2))


if __name__ == "__main__":
    main()
