"""Prepare a small, reproducible multi-generator dataset from the L2R release.

The source files do not include stable row IDs shared between generators. To
avoid assuming that list positions match, this script splits entire domains.
"""

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "datasets" / "raw" / "l2r_v1" / "l2r_data-2e0f258faa442b26ff3d28aeddcb13323b6496e3"
OUTPUT_DIR = ROOT / "datasets" / "processed" / "multigenerator_l2r_v3"
MAX_TEXT_LENGTH = 10_000
SEED = 42

# These domains have source licences listed as CC0, CC BY/CC BY-SA, MIT, or Apache 2.0.
# Domains with non-commercial, platform terms, or unclear licences are excluded.
ALLOWED_DOMAINS = [
    "ArtCulture", "Business", "Code", "EducationMaterial",
    "Environmental", "FoodCusine", "GovernmentPublic", "LegalDocument",
    "LiteratureCreativeWriting", "MedicalText", "NewsArticle",
    "TechnicalWriting", "TravelTourism",
]
GENERATOR_FILES = {
    "GPT-3-Turbo": "GPT-3.5-Turbo",
    "GPT-4o": "GPT-4o",
    "Gemini-1.5-Pro": "Gemini-1.5-Pro",
    "Llama-3-70B": "Llama-3-70B-Instruct",
}


def clean_text(value: str) -> str:
    """Normalize whitespace while retaining the words used by the classifier."""
    return " ".join(value.replace("\u00a0", " ").split()).strip()


def shingles(text: str, size: int = 3) -> set[int]:
    """Create stable word-shingle hashes for duplicate and near-duplicate checks."""
    words = re.findall(r"[\w']+", text.casefold())
    if len(words) < size:
        return set()
    hashes: set[int] = set()
    for index in range(len(words) - size + 1):
        piece = " ".join(words[index : index + size]).encode("utf-8")
        hashes.add(int.from_bytes(hashlib.blake2b(piece, digest_size=8).digest(), "big"))
    return hashes


def near_duplicate_groups(rows: list[dict[str, str]], threshold: float = 0.92) -> list[set[int]]:
    """Find likely near-copy groups with deterministic MinHash banding."""
    signatures: list[tuple[int, ...] | None] = []
    shingle_sets: list[set[int]] = []
    prime = (1 << 61) - 1
    permutations = [(1_000_003 + i * 97_409, 2_000_033 + i * 65_537) for i in range(16)]
    for row in rows:
        values = shingles(row["text"])
        shingle_sets.append(values)
        if not values:
            signatures.append(None)
            continue
        signatures.append(tuple(min((a * item + b) % prime for item in values) for a, b in permutations))

    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for row_index, signature in enumerate(signatures):
        if signature is None:
            continue
        for band in range(8):
            key = (band, signature[band * 2 : band * 2 + 2])
            buckets[key].append(row_index)

    candidates: set[tuple[int, int]] = set()
    for members in buckets.values():
        for left_pos, left in enumerate(members):
            for right in members[left_pos + 1 :]:
                candidates.add((left, right))

    parent = list(range(len(rows)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for left, right in candidates:
        left_set, right_set = shingle_sets[left], shingle_sets[right]
        union_size = len(left_set | right_set)
        similarity = len(left_set & right_set) / union_size if union_size else 0.0
        if similarity >= threshold:
            a, b = find(left), find(right)
            if a != b:
                parent[b] = a

    groups: dict[int, set[int]] = defaultdict(set)
    for index in range(len(rows)):
        groups[find(index)].add(index)
    return [group for group in groups.values() if len(group) > 1]


def load_rows() -> tuple[list[dict[str, str]], dict[str, int]]:
    if not RAW_ROOT.is_dir():
        raise SystemExit(
            f"L2R data is missing: {RAW_ROOT}. Download the pinned archive using the README instructions."
        )

    raw_rows: list[dict[str, str]] = []
    file_counts: dict[str, int] = {}
    for domain in ALLOWED_DOMAINS:
        domain_dir = RAW_ROOT / domain
        if not domain_dir.is_dir():
            raise SystemExit(f"Expected L2R domain folder is missing: {domain_dir}")
        human_file = domain_dir / "human.json"
        sources = [(human_file, "human", 0)]
        sources.extend(
            (domain_dir / f"{filename}.json", source_name, 1)
            for filename, source_name in GENERATOR_FILES.items()
        )
        for path, source_name, label in sources:
            if not path.is_file():
                raise SystemExit(f"Expected source file is missing: {path}")
            values = json.loads(path.read_text(encoding="utf-8"))
            file_counts[f"{domain}/{source_name}"] = len(values)
            for value in values:
                text = clean_text(str(value))
                if not text or len(text) > MAX_TEXT_LENGTH:
                    continue
                raw_rows.append({
                    "text": text,
                    "label": str(label),
                    "source": source_name,
                    "domain": domain,
                })

    # Remove normalized exact duplicates. If the same text has conflicting
    # human/AI labels, remove the text entirely instead of choosing a label.
    by_digest: dict[str, dict[str, str]] = {}
    conflicting: set[str] = set()
    duplicate_count = 0
    for row in raw_rows:
        digest = hashlib.sha256(row["text"].casefold().encode("utf-8")).hexdigest()
        if digest in by_digest:
            duplicate_count += 1
            if by_digest[digest]["label"] != row["label"]:
                conflicting.add(digest)
        else:
            by_digest[digest] = row
    rows = [row for key, row in by_digest.items() if key not in conflicting]

    groups = near_duplicate_groups(rows)
    near_indexes = {index for group in groups for index in group}
    # Discard all members of a near-copy cluster so no source label wins by order.
    rows = [row for index, row in enumerate(rows) if index not in near_indexes]
    counts = {
        "raw_texts_within_allowed_domains": len(raw_rows),
        "exact_duplicate_rows_removed": duplicate_count,
        "conflicting_exact_duplicate_groups_removed": len(conflicting),
        "near_duplicate_groups_removed": len(groups),
        "near_duplicate_rows_removed": len(near_indexes),
        "prepared_rows": len(rows),
    }
    return rows, {**counts, **{f"source_file::{key}": value for key, value in file_counts.items()}}


def main() -> None:
    rows, counts = load_rows()
    assignments = {
        "train": ["ArtCulture", "Business", "Code", "EducationMaterial", "Environmental",
                  "FoodCusine", "GovernmentPublic", "LegalDocument", "MedicalText"],
        "validation": ["NewsArticle", "TravelTourism"],
        "test": ["LiteratureCreativeWriting", "TechnicalWriting"],
    }
    by_split = {
        split: [row for row in rows if row["domain"] in split_domains]
        for split, split_domains in assignments.items()
    }

    # Balance only the training set by deterministic, source-stratified
    # downsampling. Validation and test retain their complete natural counts.
    original_train_counts = Counter(row["label"] for row in by_split["train"])
    human_rows = [row for row in by_split["train"] if row["label"] == "0"]
    ai_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in by_split["train"]:
        if row["label"] == "1":
            ai_by_source[row["source"]].append(row)
    ai_target = len(human_rows)
    source_names = sorted(ai_by_source)
    quotas = {source: ai_target // len(source_names) for source in source_names}
    for source in source_names[: ai_target % len(source_names)]:
        quotas[source] += 1
    rng = random.Random(SEED)
    selected_ai = [
        row
        for source in source_names
        for row in rng.sample(ai_by_source[source], quotas[source])
    ]
    balanced_train = human_rows + selected_ai
    rng.shuffle(balanced_train)
    by_split["train"] = balanced_train

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, split_rows in by_split.items():
        with (OUTPUT_DIR / f"{split_name}.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=["text", "label", "source", "domain"])
            writer.writeheader()
            writer.writerows(split_rows)

    prepared_path = OUTPUT_DIR / "prepared.csv"
    with prepared_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["text", "label", "source", "domain"])
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "dataset": "Learning to Rewrite (L2R) multi-generator corpus",
        "repository": "https://github.com/ranhli/l2r_data",
        "repository_commit": "2e0f258faa442b26ff3d28aeddcb13323b6496e3",
        "repository_archive_sha256": "9490d9015fe5c9a9d8374af1782dac1959115e8b2475bff4ca4d6af5cf0bb6f",
        "paper": "Hao et al., ACL 2025, https://aclanthology.org/2025.acl-long.322/",
        "repository_license": "CC BY 3.0; individual domain sources have their own licences, recorded in the paper.",
        "label_mapping": {"0": "human-written", "1": "ai-generated"},
        "generator_labels": list(GENERATOR_FILES.values()),
        "model_version_note": "Versions are those named in the paper; serving/API snapshots may not be pinned to immutable provider versions.",
        "allowed_domains": ALLOWED_DOMAINS,
        "excluded_domains": ["AcademicResearch", "Entertainment", "Finance", "OnlineContent", "PersonalCommunication", "ProductReview", "Religious", "Sports"],
        "excluded_domain_reason": "The paper lists mixed or unclear Creative Commons terms for AcademicResearch and non-commercial, platform terms-of-use, or unclear licensing for the other sources.",
        "split_seed": SEED,
        "split_method": "Fixed group split by the entire domain: 9 training, 2 validation, and 2 test domains. The source files have no stable shared text IDs, so list positions are not treated as paired IDs.",
        "training_balance": {
            "method": "Keep all training human rows and deterministically downsample AI rows equally across the four generator labels, then shuffle with seed 42.",
            "seed": SEED,
            "before": dict(original_train_counts),
            "after": dict(Counter(row["label"] for row in by_split["train"])),
            "selected_ai_by_source": dict(Counter(row["source"] for row in selected_ai)),
            "validation_and_test_downsampled": False,
        },
        "domain_assignment": assignments,
        "max_text_characters": MAX_TEXT_LENGTH,
        "counts": counts,
        "split_counts": {split: len(split_rows) for split, split_rows in by_split.items()},
        "split_label_counts": {
            split: dict(Counter(row["label"] for row in split_rows))
            for split, split_rows in by_split.items()
        },
        "split_source_counts": {
            split: dict(Counter(row["source"] for row in split_rows))
            for split, split_rows in by_split.items()
        },
        "known_limitations": [
            "The GitHub files contain plain text arrays without stable sample identifiers shared between generators.",
            "All text is English, and the result may not transfer to other languages or writing tasks.",
            "The dataset captures named historical model snapshots; it does not support current versions of the same products by assumption.",
            "Domain-held-out testing also changes topic distribution, so source and domain effects cannot be fully separated.",
        ],
    }
    (OUTPUT_DIR / "preparation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "backend"))
    main()
