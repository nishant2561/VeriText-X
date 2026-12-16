"""Train multi-generator TF-IDF, Linear SVM, and DistilBERT experiments."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "processed" / "multigenerator_l2r_v3"
ARTIFACT_DIR = ROOT / "backend" / "artifacts" / "multigenerator_v3"
REPORT_PATH = ARTIFACT_DIR / "metrics.json"
DIAGNOSTICS_PATH = ARTIFACT_DIR / "training_diagnostics_v3.json"
SEED = 42
SOURCES = ["GPT-3.5-Turbo", "GPT-4o", "Gemini-1.5-Pro", "Llama-3-70B-Instruct"]
MODEL_NAME = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MAX_LENGTH = 256
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
EPOCHS = 3
LEARNING_RATE = 2e-5


def read_rows(name: str) -> list[dict[str, str]]:
    path = DATA_DIR / f"{name}.csv"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run backend/scripts/prepare_multigenerator.py first.")
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise SystemExit(f"The {name} split is empty.")
    return rows


def source_rows(rows: list[dict[str, str]], held_out: str | None = None) -> list[dict[str, str]]:
    return [row for row in rows if int(row["label"]) == 0 or row["source"] != held_out]


def train_vectorizer(rows: list[dict[str, str]]) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)
    vectorizer.fit([row["text"] for row in rows])
    return vectorizer


def score_model(model: object, matrix: object) -> tuple[list[int], list[float]]:
    predicted = model.predict(matrix).astype(int).tolist()
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(matrix), dtype=float).reshape(-1).tolist()
    else:
        scores = np.asarray(model.predict_proba(matrix)[:, 1], dtype=float).tolist()
    return predicted, scores


def metric_pack(labels: list[int], predictions: list[int], scores: list[float]) -> dict[str, object]:
    if len(set(labels)) != 2:
        auc = None
    else:
        auc = float(roc_auc_score(labels, scores))
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "sample_count": len(labels),
        "label_counts": {"human_written": labels.count(0), "ai_generated": labels.count(1)},
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_ai_generated": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall_ai_generated": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1_ai_generated": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": auc,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "confusion_matrix_labels": ["human-written (0)", "ai-generated (1)"],
        "confusion_matrix_rows_true_columns_predicted": matrix.tolist(),
    }


def rows_metrics(rows: list[dict[str, str]], predictions: list[int], scores: list[float]) -> dict[str, object]:
    labels = [int(row["label"]) for row in rows]
    result: dict[str, object] = {"overall": metric_pack(labels, predictions, scores), "by_generator": {}}
    for source in SOURCES:
        indices = [index for index, row in enumerate(rows) if int(row["label"]) == 0 or row["source"] == source]
        subset_labels = [labels[index] for index in indices]
        subset_predictions = [predictions[index] for index in indices]
        subset_scores = [scores[index] for index in indices]
        result["by_generator"][source] = metric_pack(subset_labels, subset_predictions, subset_scores)
    return result


def hardware_summary() -> dict[str, object]:
    gpu = None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        gpu = result.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return {"platform": platform.platform(), "processor": platform.processor(), "logical_cpu_count": os.cpu_count(), "nvidia_gpu": gpu}


def train_classical(train: list[dict[str, str]], output_dir: Path) -> tuple[object, object, object]:
    vectorizer = train_vectorizer(train)
    matrix = vectorizer.transform([row["text"] for row in train])
    labels = [int(row["label"]) for row in train]
    logistic = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")
    svm = LinearSVC(random_state=SEED, class_weight="balanced")
    logistic.fit(matrix, labels)
    svm.fit(matrix, labels)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, output_dir / "tfidf_vectorizer.joblib")
    joblib.dump(logistic, output_dir / "logistic_regression.joblib")
    joblib.dump(svm, output_dir / "linear_svm.joblib")
    return vectorizer, logistic, svm


def load_transformer_dependencies():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as exc:
        raise SystemExit("Install PyTorch and backend/requirements-transformer.txt before this experiment.") from exc
    return torch, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def seed_all(torch: object) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_loader(rows: list[dict[str, str]], tokenizer: object, torch: object, shuffle: bool):
    from torch.utils.data import DataLoader, Dataset

    class Rows(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, index: int) -> tuple[str, int]:
            return rows[index]["text"], int(rows[index]["label"])

    def collate(batch: list[tuple[str, int]]) -> dict[str, object]:
        texts, labels = zip(*batch)
        encoded = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        return encoded

    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(Rows(), batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator if shuffle else None,
                      num_workers=0, collate_fn=collate)


def evaluate_transformer(model: object, loader: object, torch: object, device: object) -> dict[str, object]:
    model.eval()
    labels: list[int] = []
    predicted: list[int] = []
    scores: list[float] = []
    with torch.inference_mode():
        for batch in loader:
            actual = batch.pop("labels").tolist()
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            logits = model(**batch).logits
            predicted.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
            scores.extend((logits[:, 1] - logits[:, 0]).float().cpu().numpy().astype(float).tolist())
            labels.extend(actual)
    result = metric_pack(labels, predicted, scores)
    result.update({
        "score_std": float(np.std(scores)),
        "score_min": float(min(scores)),
        "score_max": float(max(scores)),
        "predicted_class_counts": {"human_written": predicted.count(0), "ai_generated": predicted.count(1)},
        "constant_scores": float(np.std(scores)) <= 1e-8,
        "single_class_predictions": len(set(predicted)) == 1,
    })
    return result


def train_transformer(train: list[dict[str, str]], validation: list[dict[str, str]], output_dir: Path,
                      held_out_source: str | None, torch: object, model_class: object,
                      tokenizer_class: object, scheduler_factory: object) -> dict[str, object]:
    seed_all(torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tokenizer_class.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, local_files_only=True)
    model = model_class.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, local_files_only=True, num_labels=2,
        label2id={"human_written": 0, "ai_generated": 1}, id2label={0: "human_written", 1: "ai_generated"},
    )
    if tokenizer.vocab_size != model.config.vocab_size or tokenizer.vocab_size < 30_000:
        raise SystemExit("Pinned tokenizer and DistilBERT vocabulary are incompatible.")
    if device.type == "cuda":
        model.gradient_checkpointing_enable()
    model.to(device)
    train_loader = make_loader(train, tokenizer, torch, True)
    validation_loader = make_loader(validation, tokenizer, torch, False)

    counts = Counter(int(row["label"]) for row in train)
    class_weights = torch.tensor([len(train) / (2 * counts[index]) for index in (0, 1)], device=device)
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_loader) / GRADIENT_ACCUMULATION)
    scheduler = scheduler_factory(optimizer, num_warmup_steps=math.ceil(steps_per_epoch * EPOCHS * 0.1),
                                  num_training_steps=steps_per_epoch * EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    log: list[dict[str, object]] = []
    best_key = (-1.0, -1.0)
    best_epoch = 0
    start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch_index, batch in enumerate(train_loader):
            labels = batch.pop("labels").to(device)
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            group_start = (batch_index // GRADIENT_ACCUMULATION) * GRADIENT_ACCUMULATION
            group_size = min(GRADIENT_ACCUMULATION, len(train_loader) - group_start)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
                loss = loss_function(logits.float(), labels) / group_size
            scaler.scale(loss).backward()
            total_loss += float(loss.detach().item()) * group_size
            if (batch_index + 1) % GRADIENT_ACCUMULATION == 0 or batch_index + 1 == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        validation_result = evaluate_transformer(model, validation_loader, torch, device)
        eligible = not validation_result["constant_scores"] and not validation_result["single_class_predictions"]
        entry = {"epoch": epoch, "mean_training_loss": total_loss / max(len(train_loader), 1),
                 "validation": validation_result, "checkpoint_eligible": eligible}
        if not eligible:
            entry["checkpoint_failure"] = "constant scores or a single predicted class"
        log.append(entry)
        print(json.dumps({"held_out_source": held_out_source or "none", **entry}), flush=True)
        key = (float(validation_result["roc_auc"] or 0.0), float(validation_result["f1_ai_generated"]))
        if eligible and key > best_key:
            best_key = key
            best_epoch = epoch
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)

    duration = time.perf_counter() - start
    if not best_epoch:
        raise SystemExit(f"No non-collapsed validation checkpoint was selected for {held_out_source or 'final'}.")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "best_epoch_by_validation_roc_auc": best_epoch,
        "best_validation_roc_auc": best_key[0],
        "best_validation_f1_ai_generated": best_key[1],
        "training_seconds": duration,
        "max_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "train_batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION,
        "class_weights": [float(value) for value in class_weights.cpu().tolist()],
        "random_seed": SEED,
        "device": str(device),
        "epoch_log": log,
        "held_out_source": held_out_source,
        "test_used_for_selection": False,
    }


def transformer_scores(model_dir: Path, rows: list[dict[str, str]], torch: object,
                       model_class: object, tokenizer_class: object) -> tuple[list[int], list[float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tokenizer_class.from_pretrained(model_dir, local_files_only=True)
    model = model_class.from_pretrained(model_dir, local_files_only=True).to(device)
    model.eval()
    predicted: list[int] = []
    scores: list[float] = []
    with torch.inference_mode():
        for offset in range(0, len(rows), 8):
            batch_rows = rows[offset : offset + 8]
            encoded = tokenizer([row["text"] for row in batch_rows], return_tensors="pt", truncation=True,
                                max_length=MAX_LENGTH, padding=True)
            encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
            logits = model(**encoded).logits
            predicted.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
            scores.extend((logits[:, 1] - logits[:, 0]).cpu().numpy().astype(float).tolist())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predicted, scores


def saved_epoch_training_record(entries: list[dict[str, object]], selected_epoch: int,
                                train_rows: list[dict[str, str]], validation_rows: list[dict[str, str]],
                                held_out_source: str | None, device: str) -> dict[str, object]:
    """Rebuild the training record from the actual console diagnostics after a run interruption."""
    selected = next(entry for entry in entries if int(entry["epoch"]) == selected_epoch)
    counts = Counter(int(row["label"]) for row in train_rows)
    return {
        "best_epoch_by_validation_roc_auc": selected_epoch,
        "best_validation_roc_auc": selected["validation_roc_auc"],
        "best_validation_f1_ai_generated": selected["validation_f1_ai_generated"],
        "training_seconds": None,
        "training_time_note": "The original training process failed during post-training evaluation before its wall-clock duration was written.",
        "max_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "train_batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION,
        "class_weights": [len(train_rows) / (2 * counts[index]) for index in (0, 1)],
        "random_seed": SEED,
        "device": device,
        "epoch_log": [
            {
                "epoch": entry["epoch"],
                "mean_training_loss": entry["mean_training_loss"],
                "validation": {
                    "sample_count": len(validation_rows),
                    "f1_ai_generated": entry["validation_f1_ai_generated"],
                    "roc_auc": entry["validation_roc_auc"],
                    "score_std": entry["validation_score_std"],
                    "predicted_class_counts": entry["predicted_class_counts"],
                    "constant_scores": False,
                    "single_class_predictions": False,
                },
                "checkpoint_eligible": entry["checkpoint_eligible"],
            }
            for entry in entries
        ],
        "held_out_source": held_out_source,
        "test_used_for_selection": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-transformer", action="store_true", help="Run classical models only.")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Evaluate existing, validation-selected v3 checkpoints without retraining.")
    args = parser.parse_args()
    if args.evaluate_only and args.skip_transformer:
        raise SystemExit("--evaluate-only uses all saved models; do not combine it with --skip-transformer.")
    if REPORT_PATH.exists():
        raise SystemExit(f"Refusing to overwrite existing experiment report: {REPORT_PATH}")
    train_all = read_rows("train")
    validation_all = read_rows("validation")
    manifest = json.loads((DATA_DIR / "preparation_manifest.json").read_text(encoding="utf-8"))
    diagnostics: dict[str, object] = {}
    transformer_setup: dict[str, object] = {"status": "not_run"}
    if args.evaluate_only:
        if not DIAGNOSTICS_PATH.is_file():
            raise SystemExit(f"Missing actual training epoch diagnostics: {DIAGNOSTICS_PATH}")
        diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))
        if not diagnostics.get("recovered_from_actual_console_epoch_logs"):
            raise SystemExit("Training diagnostics are not marked as recovered actual console logs.")
        required_transformer_files = [
            ARTIFACT_DIR / "final" / "distilbert" / "model.safetensors",
            ARTIFACT_DIR / "final" / "distilbert" / "tokenizer.json",
        ]
        for source in SOURCES:
            folder = ARTIFACT_DIR / "logo_folds" / re.sub(r"[^a-z0-9]+", "_", source.casefold()).strip("_") / "distilbert"
            required_transformer_files.extend([folder / "model.safetensors", folder / "tokenizer.json"])
        missing_transformer_files = [str(path) for path in required_transformer_files if not path.is_file()]
        if missing_transformer_files:
            raise SystemExit("Selected transformer checkpoints are missing; held-out test data was not read:\n" +
                             "\n".join(missing_transformer_files))

    fold_dirs: dict[str, Path] = {}
    fold_records: dict[str, dict[str, object]] = {}
    classical_seconds: dict[str, float] = {}

    # Fit fold models unless this command is only recovering the held-out evaluation.
    for source in SOURCES:
        train_rows = source_rows(train_all, source)
        validation_rows = source_rows(validation_all, source)
        fold_dir = ARTIFACT_DIR / "logo_folds" / re.sub(r"[^a-z0-9]+", "_", source.casefold()).strip("_")
        fold_dirs[source] = fold_dir
        fold_records[source] = {
            "training_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "held_out_source_absent_from_train_validation": all(
                row["source"] != source for row in train_rows + validation_rows if int(row["label"]) == 1
            ),
        }
        if args.evaluate_only:
            selected_epoch = diagnostics["selected_epochs_by_validation_roc_auc"][source]
            fold_records[source]["distilbert_training"] = saved_epoch_training_record(
                diagnostics["folds"][source], selected_epoch, train_rows, validation_rows,
                source, "cuda" if __import__("torch").cuda.is_available() else "cpu",
            )
        else:
            train_classical(train_rows, fold_dir)

    # Train or load deployable models on all four supported source classes.
    final_dir = ARTIFACT_DIR / "final"
    final_train_dir = final_dir / "classical"
    source_dir = final_dir / "source_estimator"
    if args.evaluate_only:
        vectorizer = joblib.load(final_train_dir / "tfidf_vectorizer.joblib")
        logistic = joblib.load(final_train_dir / "logistic_regression.joblib")
        svm = joblib.load(final_train_dir / "linear_svm.joblib")
        source_vectorizer = joblib.load(source_dir / "tfidf_vectorizer.joblib")
        source_classifier = joblib.load(source_dir / "logistic_regression.joblib")
        torch, model_class, tokenizer_class, scheduler_factory = load_transformer_dependencies()
        transformer_setup = saved_epoch_training_record(
            diagnostics["folds"]["final_all_generators"],
            diagnostics["selected_epochs_by_validation_roc_auc"]["final_all_generators"],
            train_all, validation_all, None, "cuda" if torch.cuda.is_available() else "cpu",
        )
    else:
        start = time.perf_counter()
        vectorizer, logistic, svm = train_classical(train_all, final_train_dir)
        classical_seconds["final_tfidf_models"] = time.perf_counter() - start

        source_train = [row for row in train_all if int(row["label"]) == 1]
        source_vectorizer = train_vectorizer(source_train)
        source_classifier = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")
        source_classifier.fit(source_vectorizer.transform([row["text"] for row in source_train]),
                              [row["source"] for row in source_train])
        source_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(source_vectorizer, source_dir / "tfidf_vectorizer.joblib")
        joblib.dump(source_classifier, source_dir / "logistic_regression.joblib")

    if not args.skip_transformer:
        if not args.evaluate_only:
            torch, model_class, tokenizer_class, scheduler_factory = load_transformer_dependencies()
            # Four true leave-one-generator-out DistilBERT experiments.
            for source in SOURCES:
                train_rows = source_rows(train_all, source)
                validation_rows = source_rows(validation_all, source)
                fold_transformer_dir = fold_dirs[source] / "distilbert"
                fold_records[source]["distilbert_training"] = train_transformer(
                    train_rows, validation_rows, fold_transformer_dir, source,
                    torch, model_class, tokenizer_class, scheduler_factory,
                )
            transformer_setup = train_transformer(
                train_all, validation_all, final_dir / "distilbert", None,
                torch, model_class, tokenizer_class, scheduler_factory,
            )

    # Only now load test rows. Nothing above used them for fitting or selection.
    test_rows = read_rows("test")
    test_labels = [int(row["label"]) for row in test_rows]
    test_hash = hashlib.sha256((DATA_DIR / "test.csv").read_bytes()).hexdigest()
    test_texts = [row["text"] for row in test_rows]
    final_matrix = vectorizer.transform(test_texts)
    final_logistic_pred, final_logistic_scores = score_model(logistic, final_matrix)
    final_svm_pred, final_svm_scores = score_model(svm, final_matrix)
    final_models: dict[str, object] = {
        "tfidf_logistic": rows_metrics(test_rows, final_logistic_pred, final_logistic_scores),
        "tfidf_linear_svm": rows_metrics(test_rows, final_svm_pred, final_svm_scores),
    }

    # Multi-class source estimation is a separate model and a separate report.
    source_test = [row for row in test_rows if int(row["label"]) == 1]
    source_predictions = source_classifier.predict(source_vectorizer.transform([row["text"] for row in source_test])).tolist()
    source_labels = [row["source"] for row in source_test]
    source_probabilities = source_classifier.predict_proba(source_vectorizer.transform([row["text"] for row in source_test]))
    final_models["source_estimator"] = {
        "task": "AI generator source estimation; AI texts only",
        "sample_count": len(source_test),
        "accuracy": float(accuracy_score(source_labels, source_predictions)),
        "macro_f1": float(f1_score(source_labels, source_predictions, average="macro", zero_division=0)),
        "labels": list(source_classifier.classes_),
        "confusion_matrix": confusion_matrix(source_labels, source_predictions, labels=list(source_classifier.classes_)).tolist(),
        "score_note": "Logistic Regression outputs are uncalibrated; source identity is an estimate among the four trained labels.",
        "mean_max_score": float(source_probabilities.max(axis=1).mean()),
    }

    if not args.skip_transformer:
        transformer_pred, final_transformer_scores = transformer_scores(
            final_dir / "distilbert", test_rows, torch, model_class, tokenizer_class
        )
        final_models["distilbert"] = rows_metrics(test_rows, transformer_pred, final_transformer_scores)

    logo_results: dict[str, object] = {}
    for source in SOURCES:
        folder = fold_dirs[source]
        fold_vectorizer = joblib.load(folder / "tfidf_vectorizer.joblib")
        fold_test_matrix = fold_vectorizer.transform(test_texts)
        fold_logistic = joblib.load(folder / "logistic_regression.joblib")
        fold_svm = joblib.load(folder / "linear_svm.joblib")
        log_pred, log_scores = score_model(fold_logistic, fold_test_matrix)
        svm_pred, svm_scores = score_model(fold_svm, fold_test_matrix)
        current: dict[str, object] = {
            "held_out_generator": source,
            "same_held_out_test_rows_for_models": True,
            "test_csv_sha256": test_hash,
            "tfidf_logistic": rows_metrics(test_rows, log_pred, log_scores),
            "tfidf_linear_svm": rows_metrics(test_rows, svm_pred, svm_scores),
        }
        if not args.skip_transformer:
            db_pred, db_scores = transformer_scores(folder / "distilbert", test_rows, torch, model_class, tokenizer_class)
            current["distilbert"] = rows_metrics(test_rows, db_pred, db_scores)
        for model_name in ("tfidf_logistic", "tfidf_linear_svm", *([] if args.skip_transformer else ["distilbert"])):
            per_source = current[model_name]["by_generator"]
            current[model_name]["unseen_generator_metrics"] = per_source[source]
            known_source_rows = [row for row in test_rows if int(row["label"]) == 0 or row["source"] != source]
            known_indices = [index for index, row in enumerate(test_rows) if int(row["label"]) == 0 or row["source"] != source]
            current[model_name]["known_generator_metrics"] = metric_pack(
                [int(row["label"]) for row in known_source_rows],
                [([log_pred, svm_pred][model_name == "tfidf_linear_svm"] if model_name != "distilbert" else db_pred)[index] for index in known_indices],
                [([log_scores, svm_scores][model_name == "tfidf_linear_svm"] if model_name != "distilbert" else db_scores)[index] for index in known_indices],
            )
        logo_results[source] = current

    report = {
        "experiment_id": "veritext-multigenerator-logo-v3",
        "experiment_status": "completed" if not args.skip_transformer else "classical_models_only",
        "evaluation_only_after_training_error": args.evaluate_only,
        "dataset": manifest["dataset"],
        "repository_commit": manifest["repository_commit"],
        "repository_archive_sha256": manifest["repository_archive_sha256"],
        "dataset_license": manifest["repository_license"],
        "source_families": SOURCES,
        "label_mapping": {"0": "human-written", "1": "ai-generated"},
        "split_seed": SEED,
        "split_method": manifest["split_method"],
        "domain_assignment": manifest["domain_assignment"],
        "split_counts": manifest["split_counts"],
        "split_label_counts": manifest["split_label_counts"],
        "split_source_counts": manifest["split_source_counts"],
        "prepared_rows": manifest["counts"]["prepared_rows"],
        "duplicate_exclusions": {
            "exact_duplicate_rows_removed": manifest["counts"]["exact_duplicate_rows_removed"],
            "conflicting_exact_duplicate_groups_removed": manifest["counts"]["conflicting_exact_duplicate_groups_removed"],
            "near_duplicate_groups_removed": manifest["counts"]["near_duplicate_groups_removed"],
            "near_duplicate_rows_removed": manifest["counts"]["near_duplicate_rows_removed"],
        },
        "test_csv_sha256": test_hash,
        "test_data_read_only_after_all_checkpoints_selected": True,
        "models": {
            "final_models_same_test_rows": final_models,
            "leave_one_generator_out": logo_results,
        },
        "training": {
            "seed": SEED,
            "tfidf": {"ngram_range": [1, 2], "min_df": 2, "max_features": 100_000, "sublinear_tf": True},
            "classical_models": {"LogisticRegression": "class_weight=balanced, max_iter=1000",
                                  "LinearSVC": "class_weight=balanced"},
            "transformer": transformer_setup,
            "leave_one_generator_out_transformers": fold_records,
            "classical_training_seconds_final": classical_seconds.get("final_tfidf_models"),
            "hardware": hardware_summary(),
            "scikit_learn_version": sklearn.__version__,
            "torch_version": getattr(torch, "__version__", None) if not args.skip_transformer else None,
            "transformers_version": __import__("transformers").__version__ if not args.skip_transformer else None,
        },
        "known_limitations": manifest["known_limitations"],
        "unsupported_generators": ["Claude", "Copilot", "DeepSeek", "Mistral", "Perplexity", "current model releases not in this dataset"],
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT_PATH), "experiment_status": report["experiment_status"],
                      "final_model_names": list(final_models), "test_csv_sha256": test_hash}, indent=2))


if __name__ == "__main__":
    main()
