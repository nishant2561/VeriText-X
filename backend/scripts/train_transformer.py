"""Fine-tune one DistilBERT checkpoint using training and validation CSVs only."""

import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.ml.preprocessing import normalize_text  # noqa: E402
from app.ml.transformer_model import validate_transformer_contract  # noqa: E402

DATA_DIR = ROOT / "datasets" / "processed"
ARTIFACT_DIR = ROOT / "backend" / "artifacts" / "distilbert_v2"
CONFIG_FILE = ROOT / "backend" / "artifacts" / "distilbert_training_config_v2.json"
MODEL_NAME = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
SEED = 42
MAX_LENGTH = 256
TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
EPOCHS = 3
LEARNING_RATE = 2e-5


def read_rows(name: str) -> list[dict[str, str]]:
    """Read one already-created data split without changing its rows."""
    path = DATA_DIR / f"{name}.csv"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run backend/scripts/train_baseline.py first to create the splits.")
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise SystemExit(f"The {name} split is empty.")
    return rows


def seed_everything(torch: object) -> None:
    """Seed Python, NumPy, CPU and CUDA random-number generators."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_loader(rows: list[dict[str, str]], tokenizer: object, torch: object, *, shuffle: bool):
    """Tokenize batches on demand so the full tokenized corpus stays out of RAM."""
    from torch.utils.data import DataLoader, Dataset

    class TextRows(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, index: int) -> tuple[str, int]:
            row = rows[index]
            return normalize_text(row["text"]), int(row["label"])

    def collate(batch: list[tuple[str, int]]) -> dict[str, object]:
        texts, labels = zip(*batch)
        encoded = tokenizer(
            list(texts),
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        return encoded

    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        TextRows(),
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        collate_fn=collate,
    )


def evaluate_validation(model: object, loader: object, torch: object, device: object) -> dict[str, object]:
    """Measure validation scores for checkpoint selection, never test scores."""
    model.eval()
    actual: list[int] = []
    predicted: list[int] = []
    ai_margins: list[float] = []
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels").numpy().tolist()
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            logits = model(**batch).logits
            predicted.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            ai_margins.extend((logits[:, 1] - logits[:, 0]).float().cpu().numpy().tolist())
            actual.extend(labels)
    predicted_counts = {"human_written": predicted.count(0), "ai_generated": predicted.count(1)}
    score_std = float(np.std(ai_margins))
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_ai_generated": float(precision_score(actual, predicted, pos_label=1, zero_division=0)),
        "recall_ai_generated": float(recall_score(actual, predicted, pos_label=1, zero_division=0)),
        "f1_ai_generated": float(f1_score(actual, predicted, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, ai_margins)),
        "ai_margin_std": score_std,
        "ai_margin_min": float(min(ai_margins)),
        "ai_margin_max": float(max(ai_margins)),
        "predicted_class_counts": predicted_counts,
        "constant_scores": score_std <= 1e-8,
        "single_class_predictions": min(predicted_counts.values()) == 0,
    }


def main() -> None:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as exc:
        raise SystemExit(
            "Transformer dependencies are missing. Install PyTorch using the README CUDA/CPU command, "
            "then install backend/requirements-transformer.txt."
        ) from exc

    train_rows = read_rows("train")
    validation_rows = read_rows("validation")
    # Deliberately do not read test.csv here. The separate evaluation script uses
    # it only after the best validation checkpoint has been saved.
    if any(row["source"].casefold() == "gpt-4" for row in train_rows + validation_rows):
        raise SystemExit("GPT-4 source samples must remain excluded from training and validation.")
    train_hashes = {hashlib.sha256(normalize_text(row["text"]).casefold().encode("utf-8")).hexdigest() for row in train_rows}
    validation_hashes = {hashlib.sha256(normalize_text(row["text"]).casefold().encode("utf-8")).hexdigest() for row in validation_rows}
    if train_hashes & validation_hashes:
        raise SystemExit("Duplicate normalized text overlaps training and validation.")
    seed_everything(torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    label2id = {"human_written": 0, "ai_generated": 1}
    id2label = {0: "human_written", 1: "ai_generated"}
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, num_labels=2, label2id=label2id, id2label=id2label
    )
    validate_transformer_contract(tokenizer, model.config)
    if device.type == "cuda":
        model.gradient_checkpointing_enable()
    model.to(device)

    train_loader = make_loader(train_rows, tokenizer, torch, shuffle=True)
    validation_loader = make_loader(validation_rows, tokenizer, torch, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_loader) / GRADIENT_ACCUMULATION_STEPS)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=math.ceil(steps_per_epoch * EPOCHS * 0.1),
        num_training_steps=steps_per_epoch * EPOCHS,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    validation_log: list[dict[str, object]] = []
    best_selection_key = (-1.0, -1.0)
    best_validation_roc_auc = -1.0
    best_f1 = -1.0
    best_epoch = 0
    optimizer.zero_grad(set_to_none=True)
    training_started = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        batch_count = len(train_loader)
        for batch_index, batch in enumerate(train_loader):
            labels = batch.pop("labels").to(device)
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            group_start = (batch_index // GRADIENT_ACCUMULATION_STEPS) * GRADIENT_ACCUMULATION_STEPS
            current_group_size = min(GRADIENT_ACCUMULATION_STEPS, batch_count - group_start)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(**batch, labels=labels)
                loss = output.loss / current_group_size
            scaler.scale(loss).backward()
            epoch_loss += float(loss.detach().item()) * current_group_size

            is_update_step = (batch_index + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or batch_index + 1 == batch_count
            if is_update_step:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        validation_metrics = evaluate_validation(model, validation_loader, torch, device)
        epoch_entry = {
            "epoch": epoch,
            "mean_training_loss": epoch_loss / batch_count,
            "validation": validation_metrics,
        }
        validation_log.append(epoch_entry)
        has_failure = bool(validation_metrics["constant_scores"] or validation_metrics["single_class_predictions"])
        epoch_entry["checkpoint_eligible"] = not has_failure
        if has_failure:
            reasons = []
            if validation_metrics["constant_scores"]:
                reasons.append("constant validation scores")
            if validation_metrics["single_class_predictions"]:
                reasons.append("only one predicted class")
            epoch_entry["checkpoint_failure"] = "; ".join(reasons)
        print(json.dumps(epoch_entry), flush=True)
        validation_auc = float(validation_metrics["roc_auc"])
        validation_f1 = float(validation_metrics["f1_ai_generated"])
        selection_key = (validation_auc, validation_f1)
        if not has_failure and selection_key > best_selection_key:
            best_selection_key = selection_key
            best_validation_roc_auc = validation_auc
            best_f1 = validation_f1
            best_epoch = epoch
            ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ARTIFACT_DIR, safe_serialization=True)
            tokenizer.save_pretrained(ARTIFACT_DIR)

    training_seconds = time.perf_counter() - training_started
    load_and_setup_seconds = training_started - started
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    gpu_memory_bytes = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None
    system_memory = {}
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        memory_status = MemoryStatus()
        memory_status.dwLength = ctypes.sizeof(memory_status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory_status)):
            system_memory = {
                "total_gib": round(memory_status.ullTotalPhys / 1024**3, 2),
                "available_at_run_end_gib": round(memory_status.ullAvailPhys / 1024**3, 2),
            }
    training_config = {
        "model_id": "veritext-distilbert-v2",
        "dataset": "AH&AITD Figshare article 29144348 version 1",
        "pretrained_model": MODEL_NAME,
        "pretrained_model_revision": MODEL_REVISION,
        "tokenizer_vocab_size": int(tokenizer.vocab_size),
        "model_vocab_size": int(model.config.vocab_size),
        "tokenizer_probe": {
            "text": "VeriText tokenizer vocabulary check",
            "token_ids": tokenizer.encode("VeriText tokenizer vocabulary check", add_special_tokens=False),
            "unknown_token_id": tokenizer.unk_token_id,
        },
        "training_split": "datasets/processed/train.csv",
        "validation_split": "datasets/processed/validation.csv",
        "test_split_read_during_training": False,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "training_label_counts": {"human_written": sum(int(row["label"]) == 0 for row in train_rows),
                                  "ai_generated": sum(int(row["label"]) == 1 for row in train_rows)},
        "validation_label_counts": {"human_written": sum(int(row["label"]) == 0 for row in validation_rows),
                                     "ai_generated": sum(int(row["label"]) == 1 for row in validation_rows)},
        "training_csv_sha256": hashlib.sha256((DATA_DIR / "train.csv").read_bytes()).hexdigest(),
        "validation_csv_sha256": hashlib.sha256((DATA_DIR / "validation.csv").read_bytes()).hexdigest(),
        "exact_text_hash_overlap_train_validation": 0,
        "max_length": MAX_LENGTH,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "effective_batch_size": TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
        "max_epochs": EPOCHS,
        "best_epoch_by_validation_roc_auc": best_epoch,
        "checkpoint_selection": "highest validation ROC-AUC, with AI F1 as tie-breaker; constant scores or one-class predictions are ineligible",
        "best_validation_roc_auc": best_validation_roc_auc if best_epoch else None,
        "learning_rate": LEARNING_RATE,
        "weight_decay": 0.01,
        "random_seed": SEED,
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_memory_bytes": gpu_memory_bytes,
        "system_memory": system_memory,
        "logical_cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "mixed_precision": device.type == "cuda",
        "model_load_and_setup_seconds": load_and_setup_seconds,
        "training_wall_time_seconds": training_seconds,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "epoch_log": validation_log,
        "selected_validation_f1_ai_generated": best_f1,
        "test_data_used_for_model_selection": False,
        "checkpoint_selected": bool(best_epoch),
        "held_out_ai_source": "gpt-4",
        "known_ai_source_categories_in_prepared_data": sorted(
            {row["source"] for row in train_rows + validation_rows if int(row["label"]) == 1}
            | {"gpt-4"}
        ),
    }
    CONFIG_FILE.write_text(
        json.dumps(training_config, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in training_config.items() if key != "epoch_log"}, indent=2))
    if not best_epoch:
        raise SystemExit(
            "No checkpoint was selected: every validation epoch had constant scores or predicted one class. "
            "The v2 artifact was not written."
        )


if __name__ == "__main__":
    main()
