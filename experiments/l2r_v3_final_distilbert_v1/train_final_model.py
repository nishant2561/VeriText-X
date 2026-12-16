"""Train and evaluate a separate all-source DistilBERT model on L2R v3."""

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

import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "processed" / "multigenerator_l2r_v3"
EXPERIMENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = EXPERIMENT_DIR / "artifacts" / "model"
CONFIG_PATH = EXPERIMENT_DIR / "experiment_config.json"
PROGRESS_PATH = EXPERIMENT_DIR / "training_progress.json"
VALIDATION_PATH = EXPERIMENT_DIR / "validation_selection.json"
STARTED_PATH = EXPERIMENT_DIR / "test_evaluation_started.json"
RESULT_PATH = EXPERIMENT_DIR / "evaluation_results.json"
SEED = 42
SOURCES = ["GPT-3.5-Turbo", "GPT-4o", "Gemini-1.5-Pro", "Llama-3-70B-Instruct"]
MODEL_ID = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MAX_LENGTH = 256
TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
EPOCHS = 3
LEARNING_RATE = 2e-5
MINIMUM_RECALL = 0.80


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_fingerprint(paths: list[Path]) -> dict[str, str]:
    """Hash existing project files so this isolated run can verify preservation."""
    result: dict[str, str] = {}
    for base in paths:
        for file_path in sorted(path for path in base.rglob("*") if path.is_file()):
            result[str(file_path.relative_to(ROOT))] = sha256_file(file_path)
    return result


def read_split(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"text", "label", "source", "domain"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"The {name} split is empty or lacks required columns.")
    for line_number, row in enumerate(rows, start=2):
        if row["label"] not in {"0", "1"} or not row["text"].strip():
            raise ValueError(f"Invalid text or label in {name}.csv row {line_number}.")
        if (row["label"] == "0") != (row["source"] == "human"):
            raise ValueError(f"Label/source mismatch in {name}.csv row {line_number}.")
        if row["label"] == "1" and row["source"] not in SOURCES:
            raise ValueError(f"Unsupported AI source in {name}.csv row {line_number}.")
    return rows


def norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def metric_pack(rows: list[dict[str, str]], labels: list[int], predictions: list[int], scores: list[float], threshold: float) -> dict[str, Any]:
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, _fn, _tp = matrix.ravel()
    return {
        "sample_count": len(rows),
        "human_count": labels.count(0),
        "ai_count": labels.count(1),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_ai_generated": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall_ai_generated": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1_ai_generated": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
        "human_false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "confusion_matrix_labels": ["human-written (0)", "ai-generated (1)"],
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
        "threshold_ai_logit_minus_human_logit": threshold,
        "threshold_is_calibrated_probability": False,
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "domain_counts": dict(Counter(row["domain"] for row in rows)),
    }


def hardware_info() -> dict[str, Any]:
    gpu = None
    gpu_memory_mib = None
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        gpu, memory = output.split(", ", 1)
        gpu_memory_mib = int(memory)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return {
        "platform": platform.platform(), "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(), "gpu": gpu, "gpu_memory_mib": gpu_memory_mib,
    }


def set_seeds(torch: Any) -> None:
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
        result = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        result["labels"] = torch.tensor(labels, dtype=torch.long)
        return result

    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(
        TextRows(), batch_size=TRAIN_BATCH_SIZE, shuffle=shuffle,
        generator=generator if shuffle else None, num_workers=0, collate_fn=collate,
    )


def infer_scores(model: Any, tokenizer: Any, rows: list[dict[str, str]], torch: Any, device: Any) -> tuple[list[int], list[float]]:
    predictions: list[int] = []
    scores: list[float] = []
    model.eval()
    with torch.inference_mode():
        for row in rows:
            encoded = tokenizer([row["text"]], truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
            logits = model(**{name: tensor.to(device) for name, tensor in encoded.items()}).logits[0]
            predictions.append(int(logits.argmax().item()))
            scores.append(float((logits[1] - logits[0]).cpu().item()))
    return predictions, scores


def threshold_metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, Any]:
    predictions = [int(score >= threshold) for score in scores]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, _fn, _tp = matrix.ravel()
    return {
        "threshold": float(threshold),
        "recall_ai": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "human_false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "precision_ai": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1_ai": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
    }


def choose_operating_threshold(labels: list[int], scores: list[float]) -> dict[str, Any]:
    unique_scores = np.unique(np.asarray(scores, dtype=np.float64))
    candidates = [float(value) for value in unique_scores]
    candidates.append(float(np.nextafter(unique_scores[-1], np.inf)))
    options = [threshold_metrics(labels, scores, cutoff) for cutoff in candidates]
    eligible = [item for item in options if item["recall_ai"] >= MINIMUM_RECALL]
    if not eligible:
        raise RuntimeError(f"No validation threshold retained {MINIMUM_RECALL:.0%} AI recall.")
    chosen = min(
        eligible,
        key=lambda item: (
            item["human_false_positive_rate"], -item["precision_ai"], -item["recall_ai"], -item["threshold"]
        ),
    )
    return {
        "selection_rule": f"Minimize validation human false-positive rate subject to AI recall >= {MINIMUM_RECALL:.2f}; ties prefer precision, recall, then higher cutoff.",
        "policy_recall_floor": MINIMUM_RECALL,
        "selected": chosen,
        "validation_score_range": [float(min(scores)), float(max(scores))],
        "validation_score_std": float(np.std(scores)),
    }


def main() -> None:
    if CONFIG_PATH.exists() or OUTPUT_DIR.exists() or VALIDATION_PATH.exists() or STARTED_PATH.exists() or RESULT_PATH.exists():
        raise SystemExit(f"Refusing to overwrite outputs in {EXPERIMENT_DIR}.")
    manifest_path = DATA_DIR / "preparation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("repository_commit") != "2e0f258faa442b26ff3d28aeddcb13323b6496e3":
        raise ValueError("L2R v3 source commit does not match the approved dataset.")
    if manifest.get("split_counts") != {"train": 3454, "validation": 1180, "test": 1929}:
        raise ValueError("L2R v3 split counts have changed; stopping before training.")
    if manifest.get("label_mapping") != {"0": "human-written", "1": "ai-generated"}:
        raise ValueError("Unexpected L2R label mapping; stopping before training.")

    train_rows = read_split("train")
    validation_rows = read_split("validation")
    if len(train_rows) != 3454 or len(validation_rows) != 1180:
        raise ValueError("Unexpected training/validation row counts.")
    expected_domains = manifest["domain_assignment"]
    for split_name, rows in (("train", train_rows), ("validation", validation_rows)):
        if sorted({row["domain"] for row in rows}) != sorted(expected_domains[split_name]):
            raise ValueError(f"{split_name} domains differ from the approved manifest.")
    train_hashes = {norm_hash(row["text"]) for row in train_rows}
    val_hashes = {norm_hash(row["text"]) for row in validation_rows}
    if train_hashes & val_hashes:
        raise ValueError("Exact normalized text overlap between train and validation.")

    approved_test_hash = json.loads(
        (ROOT / "experiments" / "l2r_v3_logo_baselines_v1" / "experiment_config.json").read_text(encoding="utf-8")
    )["test_csv_sha256"]
    # Test contents are deliberately not read or scored in this phase of setup.
    preservation_paths = [
        ROOT / "backend" / "artifacts",
        ROOT / "datasets",
        ROOT / "experiments" / "l2r_v3_logo_baselines_v1",
        ROOT / "experiments" / "l2r_v3_logo_threshold_validation_v1",
    ]
    preserved_before = tree_fingerprint(preservation_paths)
    config: dict[str, Any] = {
        "experiment_id": "veritext-l2r-v3-final-distilbert-v1",
        "task": "binary text classification, label 0 human-written / 1 AI-generated",
        "model_role": "all-four-known-generator training; not a leave-one-generator-out model",
        "data_directory": str(DATA_DIR.relative_to(ROOT)),
        "dataset": manifest["dataset"], "dataset_source_commit": manifest["repository_commit"],
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "train_csv_sha256": sha256_file(DATA_DIR / "train.csv"),
        "validation_csv_sha256": sha256_file(DATA_DIR / "validation.csv"),
        "test_csv_sha256_expected_from_prior_approved_experiment": approved_test_hash,
        "test_content_opened_before_threshold_selection": False,
        "train_rows": len(train_rows), "validation_rows": len(validation_rows),
        "training_label_counts": dict(Counter(row["label"] for row in train_rows)),
        "training_source_counts": dict(Counter(row["source"] for row in train_rows)),
        "validation_label_counts": dict(Counter(row["label"] for row in validation_rows)),
        "validation_source_counts": dict(Counter(row["source"] for row in validation_rows)),
        "domain_assignment": manifest["domain_assignment"],
        "seed": SEED,
        "pretrained_model": MODEL_ID, "pretrained_model_revision": MODEL_REVISION,
        "training": {
            "max_epochs": EPOCHS, "learning_rate": LEARNING_RATE, "weight_decay": 0.01,
            "max_length_tokens": MAX_LENGTH, "batch_size": TRAIN_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION, "gradient_checkpointing_on_cuda": True,
            "class_loss_weights": "inverse class frequency; train labels are balanced in approved L2R v3",
            "selection": "highest validation ROC-AUC, AI F1 tie-break; constant score or single predicted class is ineligible",
        },
        "threshold_policy": {
            "method": "lowest validation human FPR subject to at least 80% validation AI recall",
            "score": "logit_ai_generated - logit_human_written",
            "prediction_rule": "AI-generated when margin >= selected validation cutoff",
            "note": "The cutoff is model-specific and uncalibrated; it is not a probability.",
        },
        "python_version": platform.python_version(), "scikit_learn_version": sklearn.__version__,
        "hardware": hardware_info(),
        "preservation_fingerprints_before": preserved_before,
        "preservation_paths": [str(path.relative_to(ROOT)) for path in preservation_paths],
        "known_limitations": [
            "The final model sees all four supported generator families during training and is not an unseen-generator test model.",
            "The test domains are held out; domain/topic shift is confounded with generator shift.",
            "The dataset does not provide stable shared prompt IDs across sources.",
        ],
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    progress: dict[str, Any] = {"status": "training", "epochs": [], "test_rows_read": False}
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    config["torch_version"] = torch.__version__
    config["transformers_version"] = __import__("transformers").__version__
    config["cuda_available"] = torch.cuda.is_available()
    config["active_gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
        num_labels=2, label2id={"human_written": 0, "ai_generated": 1},
        id2label={0: "human_written", 1: "ai_generated"},
    )
    if tokenizer.vocab_size != model.config.vocab_size or tokenizer.vocab_size != 30522:
        raise ValueError("Tokenizer and DistilBERT vocabulary are incompatible.")
    probe = tokenizer("VeriText tokenizer probe", add_special_tokens=False)["input_ids"]
    if not probe or all(token_id == tokenizer.unk_token_id for token_id in probe):
        raise ValueError("Tokenizer probe produced only unknown-token IDs.")
    config["tokenizer_vocab_size"] = tokenizer.vocab_size
    config["tokenizer_probe_ids"] = probe
    config["tokenizer_unknown_token_id"] = tokenizer.unk_token_id
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config["device"] = str(device)
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        model.gradient_checkpointing_enable()
    model.to(device)
    train_loader = make_loader(train_rows, tokenizer, torch, True)
    validation_loader = make_loader(validation_rows, tokenizer, torch, False)
    label_counts = Counter(int(row["label"]) for row in train_rows)
    weights = torch.tensor([len(train_rows) / (2 * label_counts[label]) for label in (0, 1)], device=device)
    loss_function = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    step_count = math.ceil(len(train_loader) / GRADIENT_ACCUMULATION) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=math.ceil(step_count * 0.1), num_training_steps=step_count
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    OUTPUT_DIR.mkdir(parents=True)
    best_key = (-1.0, -1.0)
    best_epoch = 0
    training_seconds_start = time.perf_counter()
    epoch_logs: list[dict[str, Any]] = []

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

        validation_predictions, validation_scores = infer_scores(model, tokenizer, validation_rows, torch, device)
        validation_labels = [int(row["label"]) for row in validation_rows]
        validation_metrics = metric_pack(
            validation_rows, validation_labels, validation_predictions, validation_scores, 0.0
        )
        eligible = len(set(validation_predictions)) > 1 and float(np.std(validation_scores)) > 1e-8
        entry = {
            "epoch": epoch,
            "mean_training_loss": total_loss / max(len(train_loader), 1),
            "validation": validation_metrics,
            "validation_score_std": float(np.std(validation_scores)),
            "validation_predicted_class_counts": dict(Counter(validation_predictions)),
            "checkpoint_eligible": eligible,
        }
        if not eligible:
            entry["checkpoint_warning"] = "Constant validation scores or one predicted class; checkpoint not selectable."
        epoch_logs.append(entry)
        progress["epochs"] = epoch_logs
        PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(entry), flush=True)
        key = (float(validation_metrics["roc_auc"]), float(validation_metrics["f1_ai_generated"]))
        if eligible and key > best_key:
            best_key, best_epoch = key, epoch
            model.save_pretrained(OUTPUT_DIR, safe_serialization=True)
            tokenizer.save_pretrained(OUTPUT_DIR)

    training_seconds = time.perf_counter() - training_seconds_start
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not best_epoch:
        raise RuntimeError("No eligible validation-selected checkpoint was produced.")

    # Load the saved validation-selected checkpoint and choose its threshold using validation only.
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR, local_files_only=True).to(device)
    validation_predictions, validation_scores = infer_scores(model, tokenizer, validation_rows, torch, device)
    validation_labels = [int(row["label"]) for row in validation_rows]
    chosen = choose_operating_threshold(validation_labels, validation_scores)
    inference_sample = train_rows[0]["text"]
    inference_payload = tokenizer([inference_sample], truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
    inference_payload = {name: tensor.to(device) for name, tensor in inference_payload.items()}
    with torch.inference_mode():
        for _ in range(3):
            model(**inference_payload)
        timings = []
        for _ in range(20):
            before = time.perf_counter()
            model(**inference_payload)
            timings.append((time.perf_counter() - before) * 1000)
    inference_timing = {"single_text_batch_size": 1, "warmup_runs": 3, "timed_runs": len(timings),
                        "median_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95)),
                        "timing_text_source": "one training example; no text saved"}
    validation_report = {
        "selected_checkpoint_epoch": best_epoch,
        "checkpoint_selection": "highest validation ROC-AUC; AI F1 tie-break",
        "selected_validation_metrics_at_default_zero_margin": metric_pack(
            validation_rows, validation_labels, validation_predictions, validation_scores, 0.0
        ),
        "threshold_selection": chosen,
        "validation_csv_sha256": config["validation_csv_sha256"],
        "test_data_read": False,
        "test_hash_expected_from_approved_baseline": approved_test_hash,
    }
    VALIDATION_PATH.write_text(json.dumps(validation_report, indent=2) + "\n", encoding="utf-8")
    progress["selected_checkpoint_epoch"] = best_epoch
    progress["validation_threshold_selected"] = chosen["selected"]["threshold"]
    progress["validation_complete"] = True
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")

    # Fingerprint earlier folders again before test data is opened.
    preserved_after_training = tree_fingerprint(preservation_paths)
    preservation_verified = preserved_after_training == preserved_before
    if not preservation_verified:
        raise RuntimeError("An earlier artifact, dataset, or experiment changed; refusing to open test data.")
    config["preservation_verified_before_test"] = True
    config["torch_version"] = torch.__version__
    config["transformers_version"] = __import__("transformers").__version__
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    if STARTED_PATH.exists() or RESULT_PATH.exists():
        raise SystemExit("Test evaluation already started or completed; refusing a second test evaluation.")
    test_path = DATA_DIR / "test.csv"
    test_hash = sha256_file(test_path)
    if test_hash != approved_test_hash:
        raise RuntimeError("Approved held-out test file hash changed; refusing evaluation.")
    STARTED_PATH.write_text(json.dumps({
        "status": "test_evaluation_started",
        "test_csv_sha256": test_hash,
        "validation_selection_sha256": sha256_file(VALIDATION_PATH),
        "note": "Threshold was saved before test evaluation; this marker prevents a second run.",
    }, indent=2) + "\n", encoding="utf-8")
    test_rows = read_split("test")
    if sorted({row["domain"] for row in test_rows}) != sorted(expected_domains["test"]):
        raise ValueError("Test domains differ from the approved manifest.")
    test_hashes = {norm_hash(row["text"]) for row in test_rows}
    if train_hashes & test_hashes or val_hashes & test_hashes:
        raise ValueError("Exact normalized text overlap with train/validation detected in test.")

    # One test inference pass; all reported thresholded metrics use these saved scores.
    test_predictions_default, test_scores = infer_scores(model, tokenizer, test_rows, torch, device)
    test_labels = [int(row["label"]) for row in test_rows]
    cutoff = float(chosen["selected"]["threshold"])
    final_predictions = [int(score >= cutoff) for score in test_scores]
    overall = metric_pack(test_rows, test_labels, final_predictions, test_scores, cutoff)
    per_generator: dict[str, Any] = {}
    for source in SOURCES:
        indices = [i for i, row in enumerate(test_rows) if row["label"] == "0" or row["source"] == source]
        subset_rows = [test_rows[i] for i in indices]
        per_generator[source] = metric_pack(
            subset_rows,
            [test_labels[i] for i in indices],
            [final_predictions[i] for i in indices],
            [test_scores[i] for i in indices], cutoff,
        )

    model_size_bytes = sum(path.stat().st_size for path in OUTPUT_DIR.rglob("*") if path.is_file())
    model_hashes = {
        str(path.relative_to(OUTPUT_DIR)): sha256_file(path)
        for path in sorted(item for item in OUTPUT_DIR.rglob("*") if item.is_file())
    }
    results = {
        "experiment_id": "veritext-l2r-v3-final-distilbert-v1",
        "status": "completed",
        "model_role": "trained on human text and all four supported generator families; not leave-one-generator-out",
        "supported_generator_families": SOURCES,
        "unsupported_generators": ["Claude", "Copilot", "DeepSeek", "Mistral", "Perplexity", "other untested generators"],
        "test_csv_sha256": test_hash,
        "test_opened_after_checkpoint_and_threshold_fixed": True,
        "test_scored_once": True,
        "selected_epoch": best_epoch,
        "selected_validation_threshold": cutoff,
        "threshold_selection_rule": chosen["selection_rule"],
        "threshold_validation_metrics": chosen["selected"],
        "overall_test_metrics": overall,
        "per_generator_test_metrics_on_human_plus_source": per_generator,
        "training_seconds": training_seconds,
        "inference_timing": inference_timing,
        "model_artifact_size_bytes": model_size_bytes,
        "model_artifact_size_mib": model_size_bytes / (1024 * 1024),
        "model_file_sha256": model_hashes,
        "inference_requirements": {
            "python_packages": {"torch": torch.__version__, "transformers": __import__("transformers").__version__},
            "tokenizer_and_weights": "load from local artifacts/model; no runtime download required",
            "maximum_tokens": MAX_LENGTH,
            "tested_batch_size": 1,
            "device_used": str(device),
            "cpu_fallback_available_in_code": True,
            "gpu_required": False,
            "score_note": "Raw logit margin and selected cutoff are uncalibrated; not probabilities.",
        },
        "package_versions": {
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": __import__("transformers").__version__, "scikit_learn": sklearn.__version__,
        },
        "hardware": config["hardware"],
        "preservation_verified_before_test": preservation_verified,
        "prior_project_outputs_unchanged": True,
        "known_limitations": config["known_limitations"],
    }
    RESULT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    progress.update({"status": "completed", "test_rows_read": True, "test_csv_sha256": test_hash})
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": results["status"], "report": str(RESULT_PATH), "test_hash": test_hash,
                      "accuracy": overall["accuracy"], "f1": overall["f1_ai_generated"],
                      "threshold": cutoff}, indent=2))


if __name__ == "__main__":
    main()
