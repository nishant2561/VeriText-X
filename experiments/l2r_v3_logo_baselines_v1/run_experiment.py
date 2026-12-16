"""Run isolated leave-one-generator-out baseline experiments on approved L2R v3."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "processed" / "multigenerator_l2r_v3"
EXPERIMENT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = EXPERIMENT_DIR / "artifacts"
CONFIG_PATH = EXPERIMENT_DIR / "experiment_config.json"
REPORT_PATH = EXPERIMENT_DIR / "evaluation_results.json"
PROGRESS_PATH = EXPERIMENT_DIR / "training_progress.json"
SEED = 42
SOURCES = ["GPT-3.5-Turbo", "GPT-4o", "Gemini-1.5-Pro", "Llama-3-70B-Instruct"]
MODEL_ID = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MAX_LENGTH = 256
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
EPOCHS = 3
LEARNING_RATE = 2e-5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(name: str) -> list[dict[str, str]]:
    path = DATA_DIR / f"{name}.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"text", "label", "source", "domain"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} is empty or missing required columns: {sorted(required)}")
    for index, row in enumerate(rows, start=2):
        if not row["text"].strip() or row["label"] not in {"0", "1"}:
            raise ValueError(f"Invalid text or binary label at {path}, CSV row {index}.")
        if (row["label"] == "0") != (row["source"] == "human"):
            raise ValueError(f"Label/source mismatch at {path}, CSV row {index}.")
    return rows


def training_rows(rows: list[dict[str, str]], held_out: str) -> list[dict[str, str]]:
    """Keep all human examples and only AI sources other than held_out."""
    return [row for row in rows if row["label"] == "0" or row["source"] != held_out]


def metric_pack(rows: list[dict[str, str]], predictions: list[int], scores: list[float]) -> dict[str, Any]:
    labels = [int(row["label"]) for row in rows]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, _fn, _tp = matrix.ravel()
    return {
        "sample_count": len(rows),
        "human_count": labels.count(0),
        "ai_count": labels.count(1),
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "domain_counts": dict(Counter(row["domain"] for row in rows)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_ai": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall_ai": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1_ai": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "confusion_matrix_labels": ["human-written (0)", "ai-generated (1)"],
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
    }


def hardware_info() -> dict[str, Any]:
    gpu_name = None
    gpu_memory_mib = None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        gpu_name, gpu_memory_mib = result.stdout.strip().split(", ", 1)
        gpu_memory_mib = int(gpu_memory_mib)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "nvidia_gpu": gpu_name,
        "gpu_memory_mib": gpu_memory_mib,
    }


def initialize_transformer_runtime():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    return torch, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def seed_transformer(torch: Any) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_loader(rows: list[dict[str, str]], tokenizer: Any, torch: Any, shuffle: bool):
    from torch.utils.data import DataLoader, Dataset

    class TextRows(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, index: int) -> tuple[str, int]:
            return rows[index]["text"], int(rows[index]["label"])

    def collate(batch: list[tuple[str, int]]) -> dict[str, Any]:
        texts, labels = zip(*batch)
        encoded = tokenizer(
            list(texts), truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt"
        )
        encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        return encoded

    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(
        TextRows(), batch_size=BATCH_SIZE, shuffle=shuffle,
        generator=generator if shuffle else None, num_workers=0, collate_fn=collate,
    )


def evaluate_transformer(model: Any, loader: Any, torch: Any, device: Any) -> dict[str, Any]:
    model.eval()
    actual: list[int] = []
    predictions: list[int] = []
    scores: list[float] = []
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels").tolist()
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            logits = model(**batch).logits
            predictions.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
            scores.extend((logits[:, 1] - logits[:, 0]).float().cpu().numpy().astype(float).tolist())
            actual.extend(labels)
    matrix = confusion_matrix(actual, predictions, labels=[0, 1])
    tn, fp, _fn, _tp = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(actual, predictions)),
        "f1_ai": float(f1_score(actual, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, scores)),
        "score_std": float(np.std(scores)),
        "predicted_class_counts": {"human_written": predictions.count(0), "ai_generated": predictions.count(1)},
        "constant_scores": float(np.std(scores)) <= 1e-8,
        "single_class_predictions": len(set(predictions)) == 1,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
    }


def fit_transformer(
    train: list[dict[str, str]],
    validation: list[dict[str, str]],
    output_dir: Path,
    held_out: str,
    torch: Any,
    model_class: Any,
    tokenizer_class: Any,
    scheduler_factory: Any,
    progress: dict[str, Any],
) -> dict[str, Any]:
    seed_transformer(torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tokenizer_class.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    )
    model = model_class.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
        num_labels=2,
        label2id={"human_written": 0, "ai_generated": 1},
        id2label={0: "human_written", 1: "ai_generated"},
    )
    if tokenizer.vocab_size != model.config.vocab_size or tokenizer.vocab_size < 30_000:
        raise RuntimeError("Pinned tokenizer/model vocabulary check failed.")
    probe = tokenizer("A meaningful tokenizer probe", add_special_tokens=False)["input_ids"]
    if not probe or all(token == tokenizer.unk_token_id for token in probe):
        raise RuntimeError("Tokenizer probe collapsed to unknown tokens.")
    if device.type == "cuda":
        model.gradient_checkpointing_enable()
    model.to(device)

    train_loader = make_loader(train, tokenizer, torch, True)
    validation_loader = make_loader(validation, tokenizer, torch, False)
    class_counts = Counter(int(row["label"]) for row in train)
    class_weights = torch.tensor(
        [len(train) / (2 * class_counts[label]) for label in (0, 1)], device=device
    )
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_loader) / GRADIENT_ACCUMULATION)
    total_steps = steps_per_epoch * EPOCHS
    scheduler = scheduler_factory(
        optimizer, num_warmup_steps=math.ceil(total_steps * 0.1), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    output_dir.mkdir(parents=True, exist_ok=False)
    best_key = (-1.0, -1.0)
    best_epoch = 0
    epoch_log: list[dict[str, Any]] = []
    started = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for index, batch in enumerate(train_loader):
            labels = batch.pop("labels").to(device)
            inputs = {name: tensor.to(device) for name, tensor in batch.items()}
            group_start = (index // GRADIENT_ACCUMULATION) * GRADIENT_ACCUMULATION
            group_size = min(GRADIENT_ACCUMULATION, len(train_loader) - group_start)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**inputs).logits
                loss = loss_function(logits.float(), labels) / group_size
            scaler.scale(loss).backward()
            total_loss += float(loss.detach().item()) * group_size
            if (index + 1) % GRADIENT_ACCUMULATION == 0 or index + 1 == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        validation_result = evaluate_transformer(model, validation_loader, torch, device)
        eligible = not validation_result["constant_scores"] and not validation_result["single_class_predictions"]
        record = {
            "epoch": epoch,
            "mean_training_loss": total_loss / max(len(train_loader), 1),
            "validation": validation_result,
            "checkpoint_eligible": eligible,
        }
        if not eligible:
            record["checkpoint_warning"] = "Constant scores or one predicted class; not selectable."
        epoch_log.append(record)
        progress["folds"][held_out]["epochs"] = epoch_log
        PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"held_out_generator": held_out, **record}), flush=True)

        key = (float(validation_result["roc_auc"]), float(validation_result["f1_ai"]))
        if eligible and key > best_key:
            best_key = key
            best_epoch = epoch
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)

    elapsed = time.perf_counter() - started
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not best_epoch:
        raise RuntimeError(f"No usable validation-selected checkpoint for {held_out}.")
    return {
        "best_epoch_by_validation_roc_auc": best_epoch,
        "best_validation_roc_auc": best_key[0],
        "best_validation_f1_ai": best_key[1],
        "training_seconds": elapsed,
        "device": str(device),
        "class_weights": class_weights.cpu().tolist(),
        "epochs": epoch_log,
        "test_used_for_selection": False,
    }


def main() -> None:
    if REPORT_PATH.exists() or ARTIFACT_DIR.exists():
        raise SystemExit(f"Refusing to overwrite existing experiment outputs: {EXPERIMENT_DIR}")
    manifest_path = DATA_DIR / "preparation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("repository_commit") != "2e0f258faa442b26ff3d28aeddcb13323b6496e3":
        raise ValueError("L2R source commit does not match the approved v3 preparation.")
    if manifest.get("label_mapping") != {"0": "human-written", "1": "ai-generated"}:
        raise ValueError("Unexpected L2R label mapping.")
    if manifest.get("split_counts") != {"train": 3454, "validation": 1180, "test": 1929}:
        raise ValueError("Unexpected L2R v3 split counts; stop before training.")
    train_all = read_split("train")
    validation_all = read_split("validation")
    expected_domains = manifest["domain_assignment"]
    for split, rows in (("train", train_all), ("validation", validation_all)):
        actual_domains = sorted({row["domain"] for row in rows})
        if actual_domains != sorted(expected_domains[split]):
            raise ValueError(f"{split} domains differ from the approved manifest.")
        if any(row["label"] == "1" and row["source"] not in SOURCES for row in rows):
            raise ValueError(f"{split} has an AI source not listed in the approved manifest.")

    normalized_texts = [
        {hashlib.sha256(" ".join(row["text"].split()).casefold().encode("utf-8")).hexdigest() for row in rows}
        for rows in (train_all, validation_all)
    ]
    if normalized_texts[0] & normalized_texts[1]:
        raise ValueError("Exact normalized text overlap between train and validation.")

    train_hash = sha256_file(DATA_DIR / "train.csv")
    validation_hash = sha256_file(DATA_DIR / "validation.csv")
    manifest_hash = sha256_file(manifest_path)
    existing_results = [
        ROOT / "backend" / "artifacts" / "baseline_metrics_v1.json",
        ROOT / "backend" / "artifacts" / "cross_model_evaluation_v2.json",
        ROOT / "backend" / "artifacts" / "transformer_metrics_v2.json",
        ROOT / "backend" / "artifacts" / "multigenerator_v3" / "metrics.json",
    ]
    config: dict[str, Any] = {
        "experiment_id": "veritext-l2r-v3-logo-baselines-v1",
        "seed": SEED,
        "data_source": str(DATA_DIR.relative_to(ROOT)),
        "dataset": manifest["dataset"],
        "source_repository_commit": manifest["repository_commit"],
        "dataset_manifest_sha256": manifest_hash,
        "train_csv_sha256": train_hash,
        "validation_csv_sha256": validation_hash,
        "test_csv_sha256": "calculated only after all models/checkpoints are selected",
        "label_mapping": manifest["label_mapping"],
        "generator_labels": SOURCES,
        "split_method": manifest["split_method"],
        "domain_assignment": manifest["domain_assignment"],
        "split_counts": manifest["split_counts"],
        "fold_strategy": (
            "For each held-out generator, train on the existing training split's human rows and other AI rows; "
            "exclude the held-out generator's AI rows from validation and use validation ROC-AUC for DistilBERT epoch selection; "
            "final test subset contains only human rows and AI rows from that held-out generator."
        ),
        "tfidf": {"ngram_range": [1, 2], "min_df": 2, "max_features": 100000, "sublinear_tf": True},
        "logistic_regression": {"class_weight": "balanced", "max_iter": 1000, "random_state": SEED},
        "linear_svm": {"class_weight": "balanced", "random_state": SEED},
        "transformer": {
            "model_id": MODEL_ID, "revision": MODEL_REVISION, "epochs_max": EPOCHS,
            "learning_rate": LEARNING_RATE, "weight_decay": 0.01, "max_length": MAX_LENGTH,
            "train_batch_size": BATCH_SIZE, "gradient_accumulation_steps": GRADIENT_ACCUMULATION,
            "checkpoint_selection": "highest validation ROC-AUC, F1 tie-break; reject constant scores or single-class predictions",
            "score_for_roc_auc": "logit_ai - logit_human (continuous, uncalibrated)",
        },
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "hardware": hardware_info(),
        "prior_result_sha256_before_run": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in existing_results if path.is_file()
        },
        "known_design_limitations": [
            "The source files do not provide stable prompt identifiers shared across generators.",
            "The fixed test split uses held-out domains; generator shift and domain/topic shift are confounded.",
            "Training data is AI-downsampled and validation/test retain their original natural class distributions.",
        ],
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    ARTIFACT_DIR.mkdir()
    progress: dict[str, Any] = {
        "experiment_id": config["experiment_id"], "status": "running",
        "test_split_read": False, "folds": {source: {"status": "pending", "epochs": []} for source in SOURCES},
    }
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")

    torch, model_class, tokenizer_class, scheduler_factory = initialize_transformer_runtime()
    config["torch_version"] = torch.__version__
    config["transformers_version"] = __import__("transformers").__version__
    config["cuda_available"] = torch.cuda.is_available()
    config["active_gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    config["tokenizer_vocab_size"] = tokenizer_class.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    ).vocab_size
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    fitted: dict[str, dict[str, Any]] = {}
    for held_out in SOURCES:
        train_rows = training_rows(train_all, held_out)
        validation_rows = training_rows(validation_all, held_out)
        if any(row["label"] == "1" and row["source"] == held_out for row in train_rows + validation_rows):
            raise AssertionError(f"Held-out generator leaked into train/validation: {held_out}")
        fold_dir = ARTIFACT_DIR / held_out.casefold().replace(".", "").replace(" ", "_")
        fold_dir.mkdir()
        model_dir = fold_dir / "transformer"
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)
        train_texts = [row["text"] for row in train_rows]
        train_labels = [int(row["label"]) for row in train_rows]
        matrix = vectorizer.fit_transform(train_texts)
        logistic = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced").fit(matrix, train_labels)
        svm = LinearSVC(random_state=SEED, class_weight="balanced").fit(matrix, train_labels)
        joblib.dump(vectorizer, fold_dir / "tfidf_vectorizer.joblib")
        joblib.dump(logistic, fold_dir / "logistic_regression.joblib")
        joblib.dump(svm, fold_dir / "linear_svm.joblib")
        config["folds"] = config.get("folds", {})
        config["folds"][held_out] = {
            "training_rows": len(train_rows), "train_labels": dict(Counter(row["label"] for row in train_rows)),
            "training_sources": dict(Counter(row["source"] for row in train_rows)),
            "training_domains": dict(Counter(row["domain"] for row in train_rows)),
            "validation_rows": len(validation_rows),
            "validation_labels": dict(Counter(row["label"] for row in validation_rows)),
            "validation_sources": dict(Counter(row["source"] for row in validation_rows)),
            "validation_domains": dict(Counter(row["domain"] for row in validation_rows)),
            "held_out_source_absent_from_train_and_validation": True,
        }
        CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        progress["folds"][held_out]["status"] = "training_transformer"
        PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
        transformer_record = fit_transformer(
            train_rows, validation_rows, model_dir, held_out,
            torch, model_class, tokenizer_class, scheduler_factory, progress,
        )
        fitted[held_out] = {
            "vectorizer": vectorizer, "logistic": logistic, "svm": svm,
            "train_rows": train_rows, "validation_rows": validation_rows,
            "transformer_record": transformer_record, "model_dir": model_dir,
        }
        progress["folds"][held_out]["status"] = "checkpoint_selected"
        progress["folds"][held_out]["selected_epoch"] = transformer_record["best_epoch_by_validation_roc_auc"]
        PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")

    # Read test content only after all model fitting and validation-only checkpoint selection is complete.
    progress["test_split_read"] = True
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    test_all = read_split("test")
    test_hash = sha256_file(DATA_DIR / "test.csv")
    if sorted({row["domain"] for row in test_all}) != sorted(expected_domains["test"]):
        raise ValueError("Test domains differ from the approved manifest.")
    test_texts = {
        hashlib.sha256(" ".join(row["text"].split()).casefold().encode("utf-8")).hexdigest()
        for row in test_all
    }
    if normalized_texts[0] & test_texts or normalized_texts[1] & test_texts:
        raise ValueError("Exact normalized text overlap with held-out test rows.")
    report: dict[str, Any] = {
        "experiment_id": config["experiment_id"], "status": "completed",
        "test_csv_sha256": test_hash,
        "test_split_read_after_checkpoint_selection": True,
        "label_mapping": config["label_mapping"],
        "dataset": config["dataset"],
        "domain_assignment": config["domain_assignment"],
        "known_generator_and_domain_confound": config["known_design_limitations"][1],
        "folds": {},
    }
    for held_out in SOURCES:
        candidate_rows = [
            row for row in test_all if row["label"] == "0" or row["source"] == held_out
        ]
        if {row["label"] for row in candidate_rows} != {"0", "1"}:
            raise ValueError(f"Test subset for {held_out} does not contain both classes.")
        fold = fitted[held_out]
        test_matrix = fold["vectorizer"].transform([row["text"] for row in candidate_rows])
        predictions: dict[str, tuple[list[int], list[float]]] = {}
        predictions["tfidf_logistic"] = (
            fold["logistic"].predict(test_matrix).astype(int).tolist(),
            fold["logistic"].predict_proba(test_matrix)[:, 1].astype(float).tolist(),
        )
        predictions["tfidf_svm"] = (
            fold["svm"].predict(test_matrix).astype(int).tolist(),
            fold["svm"].decision_function(test_matrix).astype(float).tolist(),
        )

        tokenizer = tokenizer_class.from_pretrained(fold["model_dir"], local_files_only=True)
        model = model_class.from_pretrained(fold["model_dir"], local_files_only=True).to(
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        model.eval()
        transformer_predictions: list[int] = []
        transformer_scores: list[float] = []
        device = next(model.parameters()).device
        with torch.inference_mode():
            for start in range(0, len(candidate_rows), BATCH_SIZE):
                batch_rows = candidate_rows[start : start + BATCH_SIZE]
                encoded = tokenizer(
                    [row["text"] for row in batch_rows], truncation=True, max_length=MAX_LENGTH,
                    padding=True, return_tensors="pt",
                )
                logits = model(**{key: value.to(device) for key, value in encoded.items()}).logits
                transformer_predictions.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
                transformer_scores.extend((logits[:, 1] - logits[:, 0]).cpu().numpy().astype(float).tolist())
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        predictions["distilbert"] = (transformer_predictions, transformer_scores)
        report["folds"][held_out] = {
            "held_out_generator": held_out,
            "train_count": len(fold["train_rows"]),
            "validation_count": len(fold["validation_rows"]),
            "test_candidate_count": len(candidate_rows),
            "test_source_counts": dict(Counter(row["source"] for row in candidate_rows)),
            "test_domain_counts": dict(Counter(row["domain"] for row in candidate_rows)),
            "train_validation_exclusion_verified": True,
            "distilbert_training": fold["transformer_record"],
            "models": {
                name: metric_pack(candidate_rows, pred, score)
                for name, (pred, score) in predictions.items()
            },
        }
        print(json.dumps({"held_out_generator": held_out, "models": report["folds"][held_out]["models"]}), flush=True)
        progress["folds"][held_out]["status"] = "test_evaluated"
        PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")

    report["package_versions"] = {
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
    }
    report["hardware"] = config["hardware"]
    report["test_split_sha256"] = test_hash
    config["test_csv_sha256"] = test_hash
    config["test_hash_computed_after_checkpoint_selection"] = True
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    report["files"] = {
        "configuration": CONFIG_PATH.name,
        "training_progress": PROGRESS_PATH.name,
        "model_artifacts_directory": "artifacts/",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    progress["status"] = "completed"
    progress["test_csv_sha256"] = test_hash
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(REPORT_PATH), "test_hash": test_hash}, indent=2))


if __name__ == "__main__":
    main()
