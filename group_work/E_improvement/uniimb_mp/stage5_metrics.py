"""Shared binary metrics, strict artifact writers and seed-level inference."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, ttest_1samp

from .data_utils import strict_json_dumps


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(strict_json_dumps(data, indent=2) + "\n", encoding="utf-8")


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def lines(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def keyed(path):
    records = list(lines(path))
    result = {row["seed"]: row for row in records}
    if not records or len(result) != len(records):
        raise ValueError(f"Empty or duplicate seeds in {path}")
    return result


def paired(delta):
    """Two-sided exact signed ranks via the distribution of subset sums of doubled midranks."""
    d = np.asarray(delta, dtype=float).round(12)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all():
        raise ValueError("Invalid seed differences")
    z = d[d != 0]
    counts = {0: 1}
    ranks = (2 * rankdata(abs(z))).astype(int).tolist()
    for rank in ranks:
        nxt = counts.copy()
        for subtotal, count in counts.items():
            nxt[subtotal + rank] = nxt.get(subtotal + rank, 0) + count
        counts = nxt
    total = sum(ranks)
    pos = sum(rank for rank, x in zip(ranks, z) if x > 0)
    obs = min(pos, total - pos)
    extreme = sum(n for s, n in counts.items() if min(s, total - s) <= obs)
    return dict(n=len(d), delta=d.tolist(), mean=float(d.mean()), median=float(np.median(d)),
                sd=float(d.std()), wins_ties_losses=[int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())],
                paired_t_p=float(ttest_1samp(d, 0).pvalue) if np.ptp(d) > 0 else None,
                wilcoxon_stat=obs / 2, wilcoxon_exact_p=extreme / (2 ** len(z)))


def stats(values):
    x = np.asarray(values, dtype=float)
    return dict(mean=float(x.mean()), sd=float(x.std()))


def summarize(rows, keys):
    return {k: stats([r[k] for r in rows]) for k in keys}


def metrics(y, p, head=None):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=int)
    classes = sorted(int(c) for c in np.unique(y))
    assert y.shape == p.shape and len(classes) >= 2 and set(p.tolist()) <= set(classes)
    hit = y == p
    recalls = [float(hit[y == c].mean()) for c in classes]
    f1s = []
    for c in classes:
        denom = int((y == c).sum()) + int((p == c).sum())
        f1s.append(2.0 * int(((y == c) & hit).sum()) / denom if denom > 0 else 0.0)
    out = dict(
        macro_f1=float(np.mean(f1s)),
        micro_f1=float(hit.mean()),
        balanced_acc=float(np.mean(recalls)),
    )
    for c, rec in zip(classes, recalls):
        out[f"recall_c{c}"] = rec
    if head is not None:
        assert head.any() and (~head).any()
        out.update(head_micro_f1=float(hit[head].mean()), tail_micro_f1=float(hit[~head].mean()))
    return out


def verify_pairs(reference, candidate, seeds):
    a, b = (keyed(d / "runs.jsonl") for d in (reference, candidate))
    sa, sb = (keyed(d / "splits.jsonl") for d in (reference, candidate))
    for seed in seeds:
        assert sa[seed] == sb[seed], (candidate, seed, "split")
        for key in ("init_fingerprint", "epoch1_first_batch_ids", "truth"):
            assert a[seed][key] == b[seed][key], (candidate, seed, key)
    return dict(seeds=list(seeds), exact_split=True, exact_init_fingerprint=True, exact_epoch1_first_batch=True)
