"""Fixed-split loading and strict partition verification for UniImb-MP experiments."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


def parse_seed_spec(spec: str) -> List[int]:
    """Parse a seed specification such as ``'1,2,3'`` or ``'1-20'`` into sorted unique ints."""
    seeds: List[int] = []
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid seed range: {token}")
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(token))
    if not seeds:
        raise ValueError(f"No seeds parsed from {spec!r}")
    return seeds


def load_splits_map(source: Path) -> Dict[int, Dict[str, object]]:
    """Load seed -> split dict from an evidence ``.tar.gz``, ``.jsonl``, ``.json``, or dir."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Splits source does not exist: {source}")

    splits: Dict[int, Dict[str, object]] = {}

    if source.is_file() and source.name.endswith(".tar.gz"):
        with tarfile.open(source, "r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith("splits.jsonl"):
                    if member.name.startswith("smoke_"):
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    for raw_line in fobj.read().decode("utf-8").splitlines():
                        if not raw_line.strip():
                            continue
                        row = json.loads(raw_line)
                        seed = int(row["seed"])
                        if seed in splits:
                            raise ValueError(f"Duplicate seed {seed} found in {source}")
                        splits[seed] = row
        if not splits:
            raise ValueError(f"No non-smoke splits.jsonl entries found in {source}")
        return splits

    if source.is_file() and source.suffix == ".jsonl":
        for raw_line in source.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            splits[int(row["seed"])] = row
        return splits

    if source.is_file() and source.suffix == ".json":
        doc = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and "seed" in doc:
            splits[int(doc["seed"])] = doc
        elif isinstance(doc, list):
            for row in doc:
                splits[int(row["seed"])] = row
        else:
            for k, row in doc.items():
                splits[int(k)] = row
        return splits

    if source.is_dir():
        for path in sorted(source.rglob("*.json*")):
            if path.name.endswith(".jsonl") and not path.parent.name.startswith("smoke_"):
                for raw_line in path.read_text(encoding="utf-8").splitlines():
                    if raw_line.strip():
                        row = json.loads(raw_line)
                        splits[int(row["seed"])] = row
            elif path.suffix == ".json":
                doc = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(doc, dict) and "seed" in doc and "train" in doc:
                    splits[int(doc["seed"])] = doc
        if not splits:
            raise ValueError(f"No split files found under directory {source}")
        return splits

    raise ValueError(f"Unsupported splits source format: {source}")


def verify_split(
    split: Dict[str, object],
    labels: Sequence[int],
    num_classes: int,
    *,
    expected_train_counts: Sequence[int] | None = None,
    expected_val_counts: Sequence[int] | None = None,
) -> Dict[str, List[int]]:
    """Verify that train/validation/test form a disjoint full partition matching graph labels."""
    n_total = len(labels)
    train_idx = [int(i) for i in split["train"]]
    val_idx = [int(i) for i in split["validation"]]
    test_idx = [int(i) for i in split["test"]]

    combined = sorted(train_idx + val_idx + test_idx)
    if combined != list(range(n_total)):
        raise ValueError(
            f"Split for seed {split.get('seed')} is not a disjoint full partition of 0..{n_total - 1}"
        )

    counts: Dict[str, List[int]] = {}
    for name, idxs in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        ys = [int(labels[i]) for i in idxs]
        c = [ys.count(cls) for cls in range(num_classes)]
        counts[name] = c
        if "class_counts" in split and name in split["class_counts"]:
            if c != [int(v) for v in split["class_counts"][name]]:
                raise ValueError(
                    f"Seed {split.get('seed')} {name} class_counts {c} != recorded {split['class_counts'][name]}"
                )

    if expected_train_counts is not None and counts["train"] != list(expected_train_counts):
        raise ValueError(
            f"Seed {split.get('seed')} train counts {counts['train']} != expected {list(expected_train_counts)}"
        )
    if expected_val_counts is not None and counts["validation"] != list(expected_val_counts):
        raise ValueError(
            f"Seed {split.get('seed')} val counts {counts['validation']} != expected {list(expected_val_counts)}"
        )
    if min(counts["test"]) <= 0:
        raise ValueError(f"Seed {split.get('seed')} test set is missing a class: {counts['test']}")

    return counts


def analyze_batch_label_purity(labels: Sequence[int], batch_size: int) -> Dict[str, object]:
    """Analyze how many sequential batches of size ``batch_size`` contain only a single class."""
    n = len(labels)
    num_batches = (n + batch_size - 1) // batch_size
    single_class_batches = 0
    batch_distributions: List[Dict[int, int]] = []
    for start in range(0, n, batch_size):
        chunk = labels[start : start + batch_size]
        dist: Dict[int, int] = {}
        for y in chunk:
            yi = int(y)
            dist[yi] = dist.get(yi, 0) + 1
        batch_distributions.append(dist)
        if len(dist) == 1:
            single_class_batches += 1
    return {
        "num_samples": n,
        "batch_size": batch_size,
        "num_batches": num_batches,
        "single_class_batches": single_class_batches,
        "single_class_ratio": single_class_batches / num_batches if num_batches > 0 else 0.0,
        "batch_distributions": batch_distributions,
    }


def export_splits_jsonl(splits: Dict[int, Dict[str, object]], out_path: Path, seeds: Iterable[int]) -> None:
    """Export selected seeds to a clean JSONL file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for seed in seeds:
            if seed not in splits:
                raise KeyError(f"Seed {seed} not present in splits map")
            f.write(json.dumps(splits[seed], allow_nan=False, separators=(",", ":")) + "\n")
