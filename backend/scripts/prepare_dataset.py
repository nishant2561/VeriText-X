"""Check the downloaded workbook, clean labels, and write a prepared CSV."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "datasets" / "raw" / "ah_aitd_v1.xlsx"
OUTPUT_DIR = ROOT / "datasets" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "cleaned.csv"
MAX_MODEL_TEXT_LENGTH = 10_000


def main() -> None:
    if not RAW_FILE.is_file():
        raise SystemExit(f"Dataset workbook not found: {RAW_FILE}\nDownload it using the README steps.")

    workbook = load_workbook(RAW_FILE, read_only=True, data_only=True)
    sheet = workbook.active
    header = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True))
    expected = ["sr.no", "text", "source", "label_name", "label_id"]
    if list(header) != expected:
        raise SystemExit(f"Unexpected workbook columns: {list(header)!r}")

    selected: dict[str, dict[str, str]] = {}
    conflicting_hashes: set[str] = set()
    counts: Counter[str] = Counter()
    for values in sheet.iter_rows(min_row=2, values_only=True):
        counts["read"] += 1
        _, raw_text, source, label_name, _label_id = values
        text = normalize_cell_text(raw_text)
        source = str(source or "").strip()
        label = {"human-written": 0, "ai-generated": 1}.get(str(label_name).strip().lower())
        if not text or not source or label is None:
            counts["invalid_or_empty"] += 1
            continue
        if len(text) > MAX_MODEL_TEXT_LENGTH:
            counts["over_length_limit"] += 1
            continue

        digest = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
        record = {"text": text, "label": str(label), "source": source}
        if digest in selected:
            counts["duplicate_rows"] += 1
            if selected[digest]["label"] != record["label"]:
                conflicting_hashes.add(digest)
            continue
        selected[digest] = record

    for digest in conflicting_hashes:
        del selected[digest]
    counts["conflicting_duplicate_groups_removed"] = len(conflicting_hashes)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["text", "label", "source"])
        writer.writeheader()
        writer.writerows(selected.values())

    labels = Counter(row["label"] for row in selected.values())
    sources = Counter(row["source"] for row in selected.values())
    manifest = {
        "dataset": "AH&AITD v1, Figshare article 29144348",
        "raw_file": "datasets/raw/ah_aitd_v1.xlsx",
        "prepared_file": "datasets/processed/cleaned.csv",
        "max_text_characters": MAX_MODEL_TEXT_LENGTH,
        "label_mapping": {"0": "human-written", "1": "ai-generated"},
        "counts": dict(counts),
        "prepared_rows": len(selected),
        "label_counts": dict(labels),
        "source_counts": dict(sources),
    }
    (OUTPUT_DIR / "preparation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def normalize_cell_text(value: object) -> str:
    """Apply the same Unicode and whitespace cleanup used by the API model."""
    from app.ml.preprocessing import normalize_text

    return normalize_text(str(value)) if value is not None else ""


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "backend"))
    main()
