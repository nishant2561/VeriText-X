"""Select and document operating thresholds using validation rows only."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "experiments" / "l2r_v3_logo_baselines_v1"
DATA_DIR = ROOT / "datasets" / "processed" / "multigenerator_l2r_v3"
OUTPUT_DIR = Path(__file__).resolve().parent
THRESHOLDS_PATH = OUTPUT_DIR / "validation_thresholds.json"
SCORES_PATH = OUTPUT_DIR / "validation_scores.csv"
CONFUSION_PATH = OUTPUT_DIR / "validation_confusion_matrices.json"
MINIMUM_RECALL = 0.80
MODELS = ["tfidf_logistic", "tfidf_svm", "distilbert"]
MODEL_COLORS = {"tfidf_logistic": "#2563eb", "tfidf_svm": "#16a34a", "distilbert": "#dc2626"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def text_hash(text: str) -> str:
    normalized = " ".join(text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def metrics(labels: list[int], scores: list[float], cutoff: float, exact_default: list[int] | None = None) -> dict[str, Any]:
    predictions = exact_default if exact_default is not None else [int(score >= cutoff) for score in scores]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, _fn, _tp = matrix.ravel()
    return {
        "threshold": float(cutoff),
        "accuracy": float(np.mean(np.asarray(labels) == np.asarray(predictions))),
        "ai_precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "ai_recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "ai_f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "human_false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "confusion_matrix_labels": ["human-written (0)", "ai-generated (1)"],
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
        "predicted_class_counts": {"human_written": int(len(predictions) - sum(predictions)), "ai_generated": int(sum(predictions))},
    }


def threshold_candidates(scores: list[float]) -> list[float]:
    values = np.unique(np.asarray(scores, dtype=np.float64))
    above_max = np.nextafter(values[-1], np.inf)
    return [float(value) for value in values] + [float(above_max)]


def operating_points(labels: list[int], scores: list[float]) -> list[dict[str, Any]]:
    return [metrics(labels, scores, cutoff) for cutoff in threshold_candidates(scores)]


def select_thresholds(labels: list[int], scores: list[float], default_cutoff: float, default_predictions: list[int]) -> dict[str, Any]:
    points = operating_points(labels, scores)
    best_f1 = max(points, key=lambda row: (row["ai_f1"], row["ai_precision"], -row["human_false_positive_rate"], row["threshold"]))
    eligible = [row for row in points if row["ai_recall"] >= MINIMUM_RECALL]
    practical = min(
        eligible,
        key=lambda row: (row["human_false_positive_rate"], -row["ai_precision"], -row["ai_recall"], -row["threshold"]),
    )
    return {
        "existing_default": metrics(labels, scores, default_cutoff, default_predictions),
        "validation_best_f1": best_f1,
        "recommended_operating_point": practical,
    }


def write_pr_curve(fold: str, model_name: str, labels: list[int], scores: list[float]) -> None:
    precision, recall, thresholds = precision_recall_curve(labels, scores, pos_label=1)
    csv_path = OUTPUT_DIR / f"precision_recall_{fold_key(fold)}.csv"
    file_exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if not file_exists:
            writer.writerow(["model", "recall", "precision", "threshold"])
        for index, (p_value, r_value) in enumerate(zip(precision, recall)):
            cutoff = float(thresholds[index]) if index < len(thresholds) else "above_max_score"
            writer.writerow([model_name, float(r_value), float(p_value), cutoff])


def fold_key(source: str) -> str:
    return source.casefold().replace(".", "").replace(" ", "_")


def make_svg(fold: str, curves: dict[str, tuple[list[float], list[float]]]) -> None:
    width, height, margin = 760, 520, 64
    plot_w, plot_h = width - 2 * margin, height - 2 * margin
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Arial" font-size="18">Validation precision-recall: {escape(fold)}</text>',
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#222"/>',
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#222"/>',
        f'<text x="{width/2}" y="{height-15}" text-anchor="middle" font-family="Arial" font-size="14">AI recall</text>',
        f'<text transform="translate(18 {height/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="14">AI precision</text>',
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = margin + tick * plot_w
        y = height - margin - tick * plot_h
        elements.extend([
            f'<line x1="{x}" y1="{margin}" x2="{x}" y2="{height-margin}" stroke="#e5e7eb"/>',
            f'<line x1="{margin}" y1="{y}" x2="{width-margin}" y2="{y}" stroke="#e5e7eb"/>',
            f'<text x="{x}" y="{height-margin+20}" text-anchor="middle" font-family="Arial" font-size="11">{tick:g}</text>',
            f'<text x="{margin-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="11">{tick:g}</text>',
        ])
    for model_name, (recalls, precisions) in curves.items():
        points = sorted(zip(recalls, precisions))
        coords = " ".join(
            f"{margin + recall * plot_w:.2f},{height - margin - precision * plot_h:.2f}"
            for recall, precision in points
        )
        color = MODEL_COLORS[model_name]
        elements.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coords}"/>')
    for index, model_name in enumerate(curves):
        x = margin + index * 210
        elements.append(f'<line x1="{x}" y1="{height-35}" x2="{x+25}" y2="{height-35}" stroke="{MODEL_COLORS[model_name]}" stroke-width="3"/>')
        elements.append(f'<text x="{x+31}" y="{height-31}" font-family="Arial" font-size="12">{escape(model_name)}</text>')
    elements.append('</svg>')
    (OUTPUT_DIR / f"precision_recall_{fold_key(fold)}.svg").write_text("\n".join(elements), encoding="utf-8")


def main() -> None:
    if THRESHOLDS_PATH.exists() or SCORES_PATH.exists() or CONFUSION_PATH.exists():
        raise SystemExit("Refusing to overwrite existing validation threshold results.")
    config = json.loads((BASELINE_DIR / "experiment_config.json").read_text(encoding="utf-8"))
    rows = read_rows(DATA_DIR / "validation.csv")
    if hashlib.sha256((DATA_DIR / "validation.csv").read_bytes()).hexdigest() != config["validation_csv_sha256"]:
        raise ValueError("Validation CSV hash differs from the completed baseline experiment.")
    folds: dict[str, Any] = {}
    confusion_output: dict[str, Any] = {}
    curves_by_fold: dict[str, dict[str, tuple[list[float], list[float]]]] = {}
    score_rows: list[dict[str, Any]] = []
    torch = model_class = tokenizer_class = None

    for held_out in config["generator_labels"]:
        fold_dir = BASELINE_DIR / "artifacts" / fold_key(held_out)
        selected = [row for row in rows if row["label"] == "0" or row["source"] != held_out]
        labels = [int(row["label"]) for row in selected]
        vectorizer = joblib.load(fold_dir / "tfidf_vectorizer.joblib")
        matrix = vectorizer.transform([row["text"] for row in selected])
        logistic = joblib.load(fold_dir / "logistic_regression.joblib")
        svm = joblib.load(fold_dir / "linear_svm.joblib")
        model_data: dict[str, tuple[list[float], list[int], float, str]] = {
            "tfidf_logistic": (
                logistic.predict_proba(matrix)[:, 1].astype(float).tolist(),
                logistic.predict(matrix).astype(int).tolist(), 0.5, "class_probability_score (uncalibrated)",
            ),
            "tfidf_svm": (
                svm.decision_function(matrix).astype(float).tolist(),
                svm.predict(matrix).astype(int).tolist(), 0.0, "signed_decision_margin",
            ),
        }

        if torch is None:
            import torch as torch_module
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            torch, model_class, tokenizer_class = torch_module, AutoModelForSequenceClassification, AutoTokenizer
        model_path = fold_dir / "transformer"
        tokenizer = tokenizer_class.from_pretrained(model_path, local_files_only=True)
        transformer = model_class.from_pretrained(model_path, local_files_only=True).to(
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        device = next(transformer.parameters()).device
        transformer.eval()
        text_rows = [row["text"] for row in selected]
        transformer_scores: list[float] = []
        transformer_predictions: list[int] = []
        with torch.inference_mode():
            for index in range(0, len(text_rows), 1):
                encoded = tokenizer([text_rows[index]], truncation=True, max_length=256, padding=True, return_tensors="pt")
                logits = transformer(**{name: tensor.to(device) for name, tensor in encoded.items()}).logits
                transformer_scores.append(float((logits[:, 1] - logits[:, 0]).item()))
                transformer_predictions.append(int(logits.argmax(dim=1).item()))
        del transformer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model_data["distilbert"] = (transformer_scores, transformer_predictions, 0.0, "AI_minus_human_logit_margin")

        fold_output: dict[str, Any] = {
            "held_out_generator": held_out,
            "validation_source_counts": dict(Counter(row["source"] for row in selected)),
            "validation_domain_counts": dict(Counter(row["domain"] for row in selected)),
            "held_out_ai_source_excluded": not any(row["label"] == "1" and row["source"] == held_out for row in selected),
            "models": {},
        }
        confusion_output[held_out] = {}
        curves_by_fold[held_out] = {}
        for model_name in MODELS:
            scores, default_predictions, default_cutoff, score_kind = model_data[model_name]
            chosen = select_thresholds(labels, scores, default_cutoff, default_predictions)
            fold_output["models"][model_name] = {"score_kind": score_kind, **chosen}
            confusion_output[held_out][model_name] = {
                key: value["confusion_matrix_true_rows_predicted_columns"]
                for key, value in chosen.items()
            }
            precision, recall, _ = precision_recall_curve(labels, scores, pos_label=1)
            curves_by_fold[held_out][model_name] = (recall.astype(float).tolist(), precision.astype(float).tolist())
            write_pr_curve(held_out, model_name, labels, scores)
            recommendation = chosen["recommended_operating_point"]
            f1_choice = chosen["validation_best_f1"]
            fold_output["models"][model_name]["selection_rule"] = (
                f"Minimum validation human FPR subject to AI recall >= {MINIMUM_RECALL:.2f}; "
                "ties: higher precision, higher recall, higher threshold."
            )
            fold_output["models"][model_name]["test_evaluation_source"] = "not read in validation phase"
            for row, score, prediction in zip(selected, scores, default_predictions):
                score_rows.append({
                    "fold": held_out, "model": model_name,
                    "text_sha256": text_hash(row["text"]), "label": int(row["label"]),
                    "source": row["source"], "domain": row["domain"],
                    "score_kind": score_kind, "continuous_score": score,
                    "default_threshold_prediction": prediction,
                })
        folds[held_out] = fold_output
        make_svg(held_out, curves_by_fold[held_out])

    output = {
        "experiment_id": "veritext-l2r-v3-logo-threshold-validation-v1",
        "phase": "validation_only_threshold_selection",
        "dataset": config["dataset"],
        "validation_csv_sha256": config["validation_csv_sha256"],
        "test_csv_sha256_expected_but_test_not_opened": config["test_csv_sha256"],
        "seed": config["seed"],
        "minimum_ai_recall_policy": MINIMUM_RECALL,
        "threshold_policy_note": "80% recall is a transparent project operating target, not a generally validated optimum.",
        "test_data_read": False,
        "folds": folds,
    }
    THRESHOLDS_PATH.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    CONFUSION_PATH.write_text(json.dumps(confusion_output, indent=2) + "\n", encoding="utf-8")
    with SCORES_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    print(json.dumps({"status": "validation_thresholds_selected", "folds": list(folds), "test_data_read": False}, indent=2))


if __name__ == "__main__":
    main()
