"""Final evaluation: compare the baseline and selected transformer on one test set."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.ml.model import load_detector  # noqa: E402
from app.ml.preprocessing import normalize_text  # noqa: E402
from app.ml.transformer_model import MODEL_ID, load_transformer_detector  # noqa: E402

DATA_DIR = ROOT / "datasets" / "processed"
ARTIFACT_DIR = ROOT / "backend" / "artifacts"
UNSEEN_SOURCE = "gpt-4"


def read_rows(split: str) -> list[dict[str, str]]:
    with (DATA_DIR / f"{split}.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def calculate_metrics(labels: list[int], predictions: list[int], scores: list[float]) -> dict[str, object]:
    """Calculate binary metrics with AI-generated as the positive class."""
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_ai_generated": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall_ai_generated": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1_ai_generated": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "confusion_matrix_labels": ["human-written (0)", "ai-generated (1)"],
        "confusion_matrix_rows_true_columns_predicted": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def main() -> None:
    train_rows = read_rows("train")
    validation_rows = read_rows("validation")
    test_rows = read_rows("test")
    test_labels = [int(row["label"]) for row in test_rows]
    if set(test_labels) != {0, 1}:
        raise SystemExit("ROC-AUC needs both classes in the held-out test split.")

    split_rows = {"train": train_rows, "validation": validation_rows, "test": test_rows}
    hashes = {
        split: {hashlib.sha256(normalize_text(row["text"]).casefold().encode("utf-8")).hexdigest() for row in rows}
        for split, rows in split_rows.items()
    }
    overlap_counts = {
        "train_validation": len(hashes["train"] & hashes["validation"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "validation_test": len(hashes["validation"] & hashes["test"]),
    }
    if any(overlap_counts.values()):
        raise SystemExit(f"Exact normalized text crosses splits: {overlap_counts}")
    if any(row["source"].casefold() == UNSEEN_SOURCE for row in train_rows + validation_rows):
        raise SystemExit("GPT-4 source examples are present in training or validation.")

    labels = np.asarray(test_labels)
    baseline = load_detector()
    baseline_matrix = baseline.vectorizer.transform([normalize_text(row["text"]) for row in test_rows])
    baseline_predictions = baseline.classifier.predict(baseline_matrix).astype(int).tolist()
    baseline_scores = baseline.classifier.decision_function(baseline_matrix).astype(float).tolist()
    baseline_record_path = ARTIFACT_DIR / "baseline_training_config_v1.json"
    if not baseline_record_path.is_file():
        baseline_record_path = ARTIFACT_DIR / "baseline_metrics_v1.json"
    baseline_training_record = json.loads(baseline_record_path.read_text(encoding="utf-8"))

    transformer = load_transformer_detector()
    torch = transformer.torch
    transformer_predictions: list[int] = []
    transformer_scores: list[float] = []
    batch_size = 4
    transformer.model.eval()
    with torch.inference_mode():
        for offset in range(0, len(test_rows), batch_size):
            texts = [normalize_text(row["text"]) for row in test_rows[offset : offset + batch_size]]
            encoded = transformer.tokenizer(
                texts,
                return_tensors="pt",
                truncation=True,
                max_length=256,
                padding=True,
            )
            encoded = {name: tensor.to(transformer.device) for name, tensor in encoded.items()}
            logits = transformer.model(**encoded).logits
            transformer_predictions.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
            transformer_scores.extend((logits[:, 1] - logits[:, 0]).cpu().numpy().astype(float).tolist())

    baseline_result = calculate_metrics(test_labels, baseline_predictions, baseline_scores)
    transformer_result = calculate_metrics(test_labels, transformer_predictions, transformer_scores)
    transformer_config = json.loads((ARTIFACT_DIR / "distilbert_training_config_v2.json").read_text(encoding="utf-8"))
    source_counts = dict(Counter(row["source"] for row in test_rows))
    label_counts = {"human_written": test_labels.count(0), "ai_generated": test_labels.count(1)}
    prepared_rows = read_rows("cleaned")
    preparation = json.loads((DATA_DIR / "preparation_manifest.json").read_text(encoding="utf-8"))
    generator_labels = sorted({row["source"] for row in prepared_rows if int(row["label"]) == 1})
    deltas = {
        metric: transformer_result[metric] - baseline_result[metric]
        for metric in ("accuracy", "precision_ai_generated", "recall_ai_generated", "f1_ai_generated", "roc_auc")
    }
    report = {
        "evaluation_id": "veritext-gpt4-heldout-v2",
        "experiment_status": "corrected_tokenizer_experiment",
        "previous_transformer_experiment": {
            "model_id": "veritext-distilbert-v1",
            "status": "invalid_tokenizer_vocabulary",
            "reason": "The prior tokenizer had 5 vocabulary entries for a 30,522-token encoder and mapped ordinary text to [UNK].",
            "prior_comparison_report": "cross_model_evaluation_v1.json",
        },
        "dataset": "AH&AITD Figshare article 29144348, version 1",
        "held_out_ai_source_category": UNSEEN_SOURCE,
        "same_test_rows_for_both_models": True,
        "split_counts": {split: len(rows) for split, rows in split_rows.items()},
        "split_label_counts": {
            split: {"human_written": sum(int(row["label"]) == 0 for row in rows),
                    "ai_generated": sum(int(row["label"]) == 1 for row in rows)}
            for split, rows in split_rows.items()
        },
        "all_ai_source_labels_in_prepared_data": generator_labels,
        "test_label_counts": label_counts,
        "test_source_counts": source_counts,
        "test_csv_sha256": hashlib.sha256((DATA_DIR / "test.csv").read_bytes()).hexdigest(),
        "exact_normalized_text_overlap_between_splits": overlap_counts,
        "preparation_exclusions": preparation["counts"],
        "known_leakage_risks": [
            "The workbook has no documented paired-prompt or topic identifiers, so semantically related examples may cross splits.",
            "Human and AI texts have different source distributions; source and genre cues may affect scores.",
            "GPT-4 is a dataset source label, not a precise model-version identifier.",
        ],
        "models": {
            "baseline": {
                "model_id": "veritext-tfidf-logreg-v1",
                "training_seconds": baseline_training_record.get("training_seconds"),
                "hardware": baseline_training_record.get("hardware"),
                "test_metrics": baseline_result,
            },
            "transformer": {
                "model_id": MODEL_ID,
                "training_seconds": transformer_config["training_wall_time_seconds"],
                "training_device": transformer_config["device"],
                "hardware": {
                    "gpu_name": transformer_config["gpu_name"],
                    "gpu_memory_bytes": transformer_config["gpu_memory_bytes"],
                    "logical_cpu_count": transformer_config["logical_cpu_count"],
                    "system_memory": transformer_config["system_memory"],
                },
                "test_metrics": transformer_result,
            },
        },
        "transformer_minus_baseline_metric_delta": deltas,
    }

    (ARTIFACT_DIR / "baseline_metrics_v1.json").write_text(
        json.dumps({**baseline_training_record, "test_metrics": baseline_result}, indent=2) + "\n",
        encoding="utf-8",
    )
    (ARTIFACT_DIR / "transformer_metrics_v2.json").write_text(
        json.dumps({
            "model_id": MODEL_ID,
            "evaluation_id": report["evaluation_id"],
            "training_config": transformer_config,
            "test_metrics": transformer_result,
            "test_label_counts": label_counts,
            "test_source_counts": source_counts,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    (ARTIFACT_DIR / "cross_model_evaluation_v2.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
