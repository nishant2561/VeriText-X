"""Apply validation-selected cutoffs once to untouched L2R v3 test subsets."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "experiments" / "l2r_v3_logo_baselines_v1"
DATA_DIR = ROOT / "datasets" / "processed" / "multigenerator_l2r_v3"
OUTPUT_DIR = Path(__file__).resolve().parent
THRESHOLDS_PATH = OUTPUT_DIR / "validation_thresholds.json"
RESULT_PATH = OUTPUT_DIR / "test_threshold_results.json"
ERROR_PATH = OUTPUT_DIR / "error_analysis.json"
STARTED_PATH = OUTPUT_DIR / "test_evaluation_started.json"


def rows_from_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def normalized_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def safe_text_summary(text: str) -> dict[str, Any]:
    """Keep only structural traits; never copy source text into the error report."""
    words = re.findall(r"\b[\w'-]+\b", text)
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part]
    return {
        "character_count": len(text),
        "word_count": len(words),
        "sentence_count_estimate": len(sentences),
        "average_words_per_sentence_estimate": round(len(words) / max(len(sentences), 1), 2),
        "has_quote_marks": any(mark in text for mark in ('"', "'", "“", "”", "‘", "’")),
        "has_list_marker": bool(re.search(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+", text)),
    }


def metrics(rows: list[dict[str, str]], predictions: list[int], scores: list[float], threshold: float) -> dict[str, Any]:
    labels = [int(row["label"]) for row in rows]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, _fn, _tp = matrix.ravel()
    return {
        "selected_validation_threshold": threshold,
        "sample_count": len(rows),
        "human_count": labels.count(0), "ai_count": labels.count(1),
        "accuracy": float(accuracy_score(labels, predictions)),
        "ai_precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "ai_recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "ai_f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
        "human_false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "confusion_matrix_labels": ["human-written (0)", "ai-generated (1)"],
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "domain_counts": dict(Counter(row["domain"] for row in rows)),
    }


def main() -> None:
    if RESULT_PATH.exists() or ERROR_PATH.exists() or STARTED_PATH.exists():
        raise SystemExit("Test threshold evaluation already exists; refusing to evaluate test a second time.")
    if not THRESHOLDS_PATH.is_file():
        raise SystemExit("Run analyze_validation.py first; test rows must not be used to choose thresholds.")
    threshold_report = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    if threshold_report.get("test_data_read") is not False:
        raise ValueError("Validation threshold record does not confirm that test data was unopened.")
    baseline_config = json.loads((BASELINE_DIR / "experiment_config.json").read_text(encoding="utf-8"))
    test_path = DATA_DIR / "test.csv"
    actual_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    if actual_hash != baseline_config["test_csv_sha256"]:
        raise ValueError("The held-out test file differs from the approved baseline test hash.")

    # This is the first read of test rows in this threshold-analysis phase.
    STARTED_PATH.write_text(json.dumps({
        "status": "test_evaluation_started",
        "test_csv_sha256": actual_hash,
        "threshold_file_sha256": hashlib.sha256(THRESHOLDS_PATH.read_bytes()).hexdigest(),
        "note": "A started marker prevents an accidental second test evaluation if this process fails.",
    }, indent=2) + "\n", encoding="utf-8")
    test_all = rows_from_csv(test_path)
    models_order = ["tfidf_logistic", "tfidf_svm", "distilbert"]
    torch = model_class = tokenizer_class = None
    folds: dict[str, Any] = {}
    error_report: dict[str, Any] = {
        "text_content_saved": False,
        "selection_or_threshold_tuning_used_test": False,
        "representative_examples": {},
        "aggregate_errors": {},
    }
    for held_out in baseline_config["generator_labels"]:
        selected = [row for row in test_all if row["label"] == "0" or row["source"] == held_out]
        fold_dir = BASELINE_DIR / "artifacts" / held_out.casefold().replace(".", "").replace(" ", "_")
        vectorizer = joblib.load(fold_dir / "tfidf_vectorizer.joblib")
        matrix = vectorizer.transform([row["text"] for row in selected])
        logistic = joblib.load(fold_dir / "logistic_regression.joblib")
        svm = joblib.load(fold_dir / "linear_svm.joblib")
        scores_by_model: dict[str, list[float]] = {
            "tfidf_logistic": logistic.predict_proba(matrix)[:, 1].astype(float).tolist(),
            "tfidf_svm": svm.decision_function(matrix).astype(float).tolist(),
        }
        if torch is None:
            import torch as torch_module
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            torch, model_class, tokenizer_class = torch_module, AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = tokenizer_class.from_pretrained(fold_dir / "transformer", local_files_only=True)
        transformer = model_class.from_pretrained(fold_dir / "transformer", local_files_only=True).to(
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        transformer.eval()
        device = next(transformer.parameters()).device
        db_scores: list[float] = []
        with torch.inference_mode():
            for row in selected:
                encoded = tokenizer([row["text"]], truncation=True, max_length=256, padding=True, return_tensors="pt")
                logits = transformer(**{name: value.to(device) for name, value in encoded.items()}).logits
                db_scores.append(float((logits[:, 1] - logits[:, 0]).item()))
        del transformer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        scores_by_model["distilbert"] = db_scores

        fold_result: dict[str, Any] = {
            "held_out_generator": held_out,
            "test_rows": len(selected),
            "human_count": sum(row["label"] == "0" for row in selected),
            "held_out_ai_count": sum(row["label"] == "1" for row in selected),
            "test_domain_counts": dict(Counter(row["domain"] for row in selected)),
            "models": {},
        }
        for model_name in models_order:
            threshold_record = threshold_report["folds"][held_out]["models"][model_name]
            cutoff = float(threshold_record["recommended_operating_point"]["threshold"])
            scores = scores_by_model[model_name]
            predictions = [int(score >= cutoff) for score in scores]
            fold_result["models"][model_name] = metrics(selected, predictions, scores, cutoff)

            labels = [int(row["label"]) for row in selected]
            fp_indices = [i for i, (truth, pred) in enumerate(zip(labels, predictions)) if truth == 0 and pred == 1]
            fn_indices = [i for i, (truth, pred) in enumerate(zip(labels, predictions)) if truth == 1 and pred == 0]
            representative: dict[str, list[dict[str, Any]]] = {"false_positives": [], "false_negatives": []}
            for error_name, indices in (("false_positives", fp_indices), ("false_negatives", fn_indices)):
                for index in sorted(indices, key=lambda i: normalized_hash(selected[i]["text"]))[:2]:
                    row = selected[index]
                    representative[error_name].append({
                        "text_sha256": normalized_hash(row["text"]),
                        "source": row["source"], "domain": row["domain"],
                        "model_score": scores[index], "selected_threshold": cutoff,
                        **safe_text_summary(row["text"]),
                    })
            error_report["representative_examples"][f"{held_out}/{model_name}"] = representative
            error_report["aggregate_errors"][f"{held_out}/{model_name}"] = {
                "false_positive_count": len(fp_indices), "false_negative_count": len(fn_indices),
                "false_positive_domains": dict(Counter(selected[i]["domain"] for i in fp_indices)),
                "false_negative_domains": dict(Counter(selected[i]["domain"] for i in fn_indices)),
                "false_positive_median_words": float(np.median([safe_text_summary(selected[i]["text"])["word_count"] for i in fp_indices])) if fp_indices else None,
                "false_negative_median_words": float(np.median([safe_text_summary(selected[i]["text"])["word_count"] for i in fn_indices])) if fn_indices else None,
            }
        folds[held_out] = fold_result

    result = {
        "experiment_id": "veritext-l2r-v3-logo-threshold-validation-v1",
        "status": "completed_single_selected_threshold_evaluation",
        "threshold_source": "validation_thresholds.json; validation only",
        "test_csv_sha256": actual_hash,
        "test_rows_read_once_after_threshold_selection": True,
        "folds": folds,
    }
    error_report["test_csv_sha256"] = actual_hash
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    ERROR_PATH.write_text(json.dumps(error_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "test_hash": actual_hash, "folds": list(folds)}, indent=2))


if __name__ == "__main__":
    main()
