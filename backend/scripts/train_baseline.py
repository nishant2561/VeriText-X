"""Train and evaluate the reproducible TF-IDF + Logistic Regression baseline."""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import platform
import subprocess
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.ml.preprocessing import normalize_text  # noqa: E402

DATA_FILE = ROOT / "datasets" / "processed" / "cleaned.csv"
OUTPUT_DIR = ROOT / "datasets" / "processed"
ARTIFACT_DIR = ROOT / "backend" / "artifacts"
METRICS_FILE = ROOT / "backend" / "artifacts" / "baseline_metrics_v1.json"
TRAINING_RECORD_FILE = ROOT / "backend" / "artifacts" / "baseline_training_config_v1.json"
RANDOM_SEED = 42
UNSEEN_GENERATOR = "gpt-4"
LABELS = [0, 1]


def read_prepared_data() -> list[dict[str, str]]:
    if not DATA_FILE.is_file():
        raise SystemExit(r"Prepared data is missing. Run: python backend\scripts\prepare_dataset.py")
    with DATA_FILE.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows or {int(row["label"]) for row in rows} != {0, 1}:
        raise SystemExit("Prepared CSV must contain both documented labels (0 and 1).")
    return rows


def write_split(name: str, rows: list[dict[str, str]]) -> None:
    with (OUTPUT_DIR / f"{name}.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["text", "label", "source"])
        writer.writeheader()
        writer.writerows(rows)


def hardware_summary() -> dict[str, object]:
    """Capture the CPU and optional NVIDIA GPU visible during this run."""
    gpu = None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        gpu = result.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": __import__("os").cpu_count(),
        "training_device": "cpu",
        "nvidia_gpu": gpu,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--defer-test-evaluation",
        action="store_true",
        help="Train and create the fixed splits, but leave test scoring to the final comparison script.",
    )
    args = parser.parse_args()

    random.seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_prepared_data()

    # Keep every sample from the chosen AI source out of training and validation.
    unseen_ai = [row for row in rows if int(row["label"]) == 1 and row["source"].casefold() == UNSEEN_GENERATOR]
    known_ai = [row for row in rows if int(row["label"]) == 1 and row["source"].casefold() != UNSEEN_GENERATOR]
    humans = [row for row in rows if int(row["label"]) == 0]
    if not unseen_ai:
        raise SystemExit(f"No AI examples for held-out source {UNSEEN_GENERATOR!r} were found.")

    human_train_val, human_test = train_test_split(
        humans, test_size=0.20, random_state=RANDOM_SEED,
        stratify=[row["label"] for row in humans],
    )
    human_train, human_validation = train_test_split(
        human_train_val, test_size=0.15, random_state=RANDOM_SEED,
        stratify=[row["label"] for row in human_train_val],
    )
    ai_train, ai_validation = train_test_split(
        known_ai, test_size=0.15, random_state=RANDOM_SEED,
        stratify=[row["label"] for row in known_ai],
    )

    train_rows = human_train + ai_train
    validation_rows = human_validation + ai_validation
    test_rows = human_test + unseen_ai
    split_rows = {"train": train_rows, "validation": validation_rows, "test": test_rows}
    split_hashes = {
        name: {hashlib.sha256(normalize_text(row["text"]).casefold().encode("utf-8")).hexdigest() for row in split}
        for name, split in split_rows.items()
    }
    if (split_hashes["train"] & split_hashes["validation"] or
            split_hashes["train"] & split_hashes["test"] or
            split_hashes["validation"] & split_hashes["test"]):
        raise SystemExit("Duplicate normalized text crosses data splits; training stopped to prevent leakage.")
    if any(row["source"].casefold() == UNSEEN_GENERATOR for row in train_rows + validation_rows):
        raise SystemExit("Held-out generator leaked into training or validation.")
    for name, split in split_rows.items():
        write_split(name, split)

    # The vectorizer is fitted only on training documents. Validation and test
    # text is transformed after fitting and never changes its vocabulary/IDF.
    vectorizer = TfidfVectorizer(
        preprocessor=normalize_text,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True,
    )
    training_started = time.perf_counter()
    x_train = vectorizer.fit_transform([row["text"] for row in train_rows])
    classifier = LogisticRegression(random_state=RANDOM_SEED, max_iter=1_000)
    classifier.fit(x_train, [int(row["label"]) for row in train_rows])
    baseline_training_seconds = time.perf_counter() - training_started

    training_record = {
        "model_id": "veritext-tfidf-logreg-v1",
        "held_out_ai_source": UNSEEN_GENERATOR,
        "seed": RANDOM_SEED,
        "split_counts": {name: len(split) for name, split in split_rows.items()},
        "split_label_counts": {name: dict(Counter(row["label"] for row in split)) for name, split in split_rows.items()},
        "vectorizer": {"ngram_range": [1, 2], "min_df": 2, "max_features": 100_000, "sublinear_tf": True},
        "classifier": {"name": "LogisticRegression", "max_iter": 1_000, "random_state": RANDOM_SEED},
        "prepared_csv_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
        "scikit_learn_version": sklearn.__version__,
        "training_seconds": baseline_training_seconds,
        "hardware": hardware_summary(),
        "score_note": "API score is an uncalibrated signed decision margin, not a probability or confidence.",
    }

    joblib.dump(vectorizer, ARTIFACT_DIR / "tfidf_vectorizer_v1.joblib")
    joblib.dump(classifier, ARTIFACT_DIR / "logistic_regression_v1.joblib")
    training_record["test_evaluation_deferred"] = args.defer_test_evaluation
    TRAINING_RECORD_FILE.write_text(json.dumps(training_record, indent=2) + "\n", encoding="utf-8")

    if args.defer_test_evaluation:
        print(json.dumps(training_record, indent=2))
        return

    test_texts = [row["text"] for row in test_rows]
    test_labels = [int(row["label"]) for row in test_rows]
    predictions = classifier.predict(vectorizer.transform(test_texts))
    decision_scores = classifier.decision_function(vectorizer.transform(test_texts))
    matrix = confusion_matrix(test_labels, predictions, labels=LABELS)
    metrics = {
        **training_record,
        "evaluation": "held-out GPT-4 source plus held-out human samples",
        "test_source_counts": dict(Counter(row["source"] for row in test_rows)),
        "test_metrics": {
            "accuracy": float(accuracy_score(test_labels, predictions)),
            "precision_ai_generated": float(precision_score(test_labels, predictions, pos_label=1, zero_division=0)),
            "recall_ai_generated": float(recall_score(test_labels, predictions, pos_label=1, zero_division=0)),
            "f1_ai_generated": float(f1_score(test_labels, predictions, pos_label=1, zero_division=0)),
            "roc_auc": float(roc_auc_score(test_labels, decision_scores)),
        },
        "confusion_matrix_labels": ["human-written (0)", "ai-generated (1)"],
        "confusion_matrix_rows_true_columns_predicted": matrix.tolist(),
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
