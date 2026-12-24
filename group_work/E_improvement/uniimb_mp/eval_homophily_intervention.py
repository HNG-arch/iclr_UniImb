"""Controlled same-class peer interventions and the independent shuffled-log recheck."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))
from uniimb_mp.data_utils import (FlexibleGraphDataset, batch_to_device, load_tu_dataset_local,
                                  resolve_device_strict, strict_json_dumps)
from uniimb_mp.stage5_eval import replay, verified
from uniimb_mp.stage5_metrics import keyed, lines, paired, save, summarize, write_csv

NAMES = ("A", "E_ema_ste")
FIELDS = ("p_true_all", "p_true_c0", "p_true_c1", "acc_all", "acc_c0", "acc_c1")


def sample_batches(ids, y, seed, levels, targets_per_class, repeats, batch_size=32, rng_seed=202600):
    rng = np.random.default_rng(rng_seed + seed)
    assert len(ids) == len(set(ids)) == len(y) and set(y) == {0, 1}
    labels = dict(zip(ids, y))
    pools = [np.array([i for i in ids if labels[i] == c]) for c in range(2)]
    assert min(map(len, pools)) >= batch_size
    targets = [rng.choice(p, size=min(targets_per_class, len(p)), replace=False) for p in pools]
    for c, group in enumerate(targets):
        for t in group.tolist():
            same = pools[c][pools[c] != t]
            for k in levels:
                for rep in range(repeats):
                    a = rng.choice(same, k, replace=False)
                    b = rng.choice(pools[1-c], batch_size-1-k, replace=False)
                    peers = rng.permutation(np.concatenate([a, b])).tolist()
                    assert t not in peers and len(set(peers)) == batch_size-1
                    assert sum(labels[i] == c for i in peers) == k
                    yield dict(seed=seed, target_id=t, label=c, k_same=k, repeat=rep, peer_ids=peers)


@torch.no_grad()
def predict_shared(models, batch, device, label):
    batch_to_device(batch, device)
    g = batch["data"]
    assert batch["valid_len"] == len(g.y) and int(g.y[0]) == label
    result = {}
    for name, (model, bias) in models.items():
        assert not model.training and not model.eval_pertu
        logp, _ = model(g, g.x, g.pos_enc, g.adj_t, g.ptr, None, bias, alpha=0.0)
        prob = logp[0].double().exp()
        pred = int(prob.argmax())
        result[name] = dict(p_true=float(prob[label]), pred=pred, correct=int(pred == label))
    return result


def recheck(folder):
    table = {"tail_excluded": 1, "tie_break": "earlier permutation first in both tails",
             "unit": "accuracy difference in percentage points"}
    for name in NAMES:
        splits = keyed(folder / name / "splits.jsonl")
        runs = keyed(folder / name / "runs.jsonl")
        grouped = defaultdict(list)
        for row in lines(folder / (name + "_shuffled") / "permutations.jsonl"):
            grouped[row["seed"]].append(row)
        assert sorted(grouped) == list(range(1, 21))
        diffs = defaultdict(list)
        for seed, batches in sorted(grouped.items()):
            assert [b["permutation_index"] for b in batches] == list(range(20))
            ids = splits[seed]["test"]
            y = np.array(runs[seed]["truth"])
            assert len(set(ids)) == len(y) == 513
            scores = defaultdict(list)
            for r in batches:
                order = r["positions"]
                assert sorted(order) == list(range(len(ids)))
                for group in np.reshape(order[:512], (16, 32)):
                    counts = np.bincount(y[group], minlength=2)
                    for j in group:
                        scores[ids[j]].append((counts[y[j]]-1, int(r["pred_aligned"][j] == y[j])))
            assert len(scores) == 513
            for k in (3, 5, 7):
                def hits(g, sign):
                    return sum(x[1] for x in sorted(g, key=lambda x: sign*x[0])[:k])
                assert min(map(len, scores.values())) >= 2*k
                lo, hi = [100*sum(hits(g, s) for g in scores.values())/(len(scores)*k) for s in (1, -1)]
                diffs[k].append(dict(seed=seed, low_pct=lo, high_pct=hi, delta_pp=hi-lo))
        table[name] = {str(k): dict(per_seed=rows, overall=paired([r["delta_pp"] for r in rows]),
                                     excluding_seed_18=paired([r["delta_pp"] for r in rows if r["seed"] != 18]),
                                     accuracy=summarize(rows, ("low_pct", "high_pct")))
                       for k, rows in diffs.items()}
    return table


def reduce_seed(records, levels, repeats, bs):
    rows, flips = [], []
    seed = records[0]["seed"]
    for name in NAMES:
        for k in levels:
            subset = [r for r in records if r["k_same"] == k]
            row = dict(model=name, seed=seed, k_same=k, homophily_ratio=k/(bs-1))
            for field, prefix in (("p_true", "p_true"), ("correct", "acc")):
                for c, tag in ((None, "all"), (0, "c0"), (1, "c1")):
                    row[prefix+"_"+tag] = float(np.mean([r[name][field] for r in subset if c is None or r["label"] == c]))
            rows.append(row)
        by_target = defaultdict(list)
        for r in records:
            by_target[r["target_id"]].append(r)
        votes, repeat_flips, any_flips, spans = [], [], [], []
        for group in by_target.values():
            assert [(r["k_same"], r["repeat"]) for r in group] == [(k, j) for k in levels for j in range(repeats)]
            preds = np.array([r[name]["pred"] for r in group]).reshape(len(levels), repeats)
            votes.append((preds[0].mean() > .5) != (preds[-1].mean() > .5))
            repeat_flips.extend(preds[0] != preds[-1])
            any_flips.append(np.ptp(preds) > 0)
            spans.append(np.ptp([r[name]["p_true"] for r in group]))
        flips.append(dict(model=name, seed=seed, targets=len(votes), majority_vote_flip_rate=float(np.mean(votes)),
                          repeat_flip_rate=float(np.mean(repeat_flips)), any_flip_rate=float(np.mean(any_flips)),
                          max_abs_delta_p_true=float(max(spans))))
    return rows, flips


def summarize_intervention(out, rows, flips, levels, checks):
    write_csv(out / "per_seed_levels.csv", rows)
    write_csv(out / "per_seed_flips.csv", flips)
    report = dict(checks, guard_receipt="verification.json", models={}, unit="fractions, population SD")
    md = ["# Controlled peer composition", "", "Means ± population SD across seeds, in fractions.", "",
          "| Model | Same peers | " + " | ".join(FIELDS) + " |", "|" + "---|"*8]
    for name in NAMES:
        by_k = {k: [r for r in rows if r["model"] == name and r["k_same"] == k] for k in levels}
        summary = {k: summarize(group, FIELDS) for k, group in by_k.items()}
        for k, values in summary.items():
            md.append(f"| {name} | {k} | " + " | ".join(f"{s['mean']:.7f} ± {s['sd']:.7f}" for s in values.values())+" |")
        delta = {key: paired([b[key]-a[key] for a,b in zip(by_k[levels[0]],by_k[levels[-1]])]) for key in FIELDS}
        f = [r for r in flips if r["model"] == name]
        rates = {key: float(np.mean([r[key] for r in f])) for key in
                 ("majority_vote_flip_rate", "repeat_flip_rate", "any_flip_rate")}
        report["models"][name] = dict(levels=summary, endpoint_delta=delta, targets=sum(r["targets"] for r in f),
                                      max_abs_delta_p_true=max(r["max_abs_delta_p_true"] for r in f), **rates)
    md += ["", f"## Paired differences for {levels[-1]} versus {levels[0]} same-class peers", "",
           "| Model | Metric | Mean | W/T/L | Paired t p | Exact Wilcoxon p |","|---|---|---|---|---|---|"]
    for name, data in report["models"].items():
        for key, s in data["endpoint_delta"].items():
            md.append(f"| {name} | {key} | {s['mean']:.9g} | {s['wins_ties_losses']} | {s['paired_t_p']} | {s['wilcoxon_exact_p']} |")
    md += ["", "| Model | Targets | Majority flip | Repeat flip | Any flip | Max probability span |",
           "|---|---|---|---|---|---|"]
    for name,d in report["models"].items():
        md.append(f"| {name} | {d['targets']} | {d['majority_vote_flip_rate']} | {d['repeat_flip_rate']} | {d['any_flip_rate']} | {d['max_abs_delta_p_true']} |")
    save(out / "summary.json", report)
    (out / "summary.md").write_text("\n".join(md)+"\n")


def main():
    p = argparse.ArgumentParser()
    for suffix in ("a", "e"):
        p.add_argument("--checkpoints_"+suffix, type=Path, nargs="+")
        p.add_argument("--runs_jsonl_"+suffix, type=Path)
    p.add_argument("--data_root", type=Path)
    p.add_argument("--output_dir", type=Path, default=HERE / "runs/stage5/homophily_intervention")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--levels", default="0,8,16,24,31")
    p.add_argument("--observational", type=Path, help="Only recheck shuffled logs in this Stage 3b folder")
    for key, value in dict(batch_size=32, targets_per_class=40, repeats=5, rng_seed=202600).items():
        p.add_argument("--"+key, type=int, default=value)
    args = p.parse_args()
    out = args.output_dir
    if args.observational:
        save(out / "observational_recheck.json", recheck(args.observational))
        return
    levels = list(map(int, args.levels.split(",")))
    assert levels == sorted(set(levels)) and levels[0] == 0 and levels[-1] == args.batch_size-1
    assert args.repeats > 0 and args.repeats % 2 and args.targets_per_class > 0
    device = resolve_device_strict(args.device)
    ds, _, _ = load_tu_dataset_local("PROTEINS", pos_enc_dim=1, data_root=args.data_root)
    collate = FlexibleGraphDataset([], args.batch_size, pad_to_batch_size=False).collate_batch
    sources = [(paths, keyed(log)) for paths, log in
               [(args.checkpoints_a, args.runs_jsonl_a), (args.checkpoints_e, args.runs_jsonl_e)]]
    assert all(len(paths) == 20 and sorted(runs) == list(range(1, 21)) for paths, runs in sources)
    rows, flips, audit = [], [], []
    out.mkdir(parents=True, exist_ok=True)
    with (out / "interventions.jsonl").open("x") as raw:
        for seed in range(1, 21):
            with ExitStack() as stack:
                models = {}
                for name, (paths, runs) in zip(NAMES, sources):
                    path, = [f for f in paths if f.name == f"best_seed{seed}.pt"]
                    ck, model, bias, graphs, ref, _ = stack.enter_context(replay(path, seed, runs[seed], ds, device, audit))
                    if name == "A":
                        ids, y = ck["split"]["test"], ref[2].tolist()
                        lookup = dict(zip(ids, graphs))
                        assert Counter(y) == {0: 123, 1: 390} and model.memory_mode == "batch"
                    else:
                        assert ids == ck["split"]["test"] and ref[2].tolist() == y and model.memory_mode == "ema"
                        assert ck["resolved_config"]["ema_train_read"] == "ste_blend"
                    models[name] = (model, bias)
                records = []
                for r in sample_batches(ids, y, seed, levels, args.targets_per_class, args.repeats,
                                        args.batch_size, args.rng_seed):
                    batch = collate([lookup[i] for i in [r["target_id"]] + r["peer_ids"]])
                    r.update(predict_shared(models, batch, device, r["label"]))
                    raw.write(strict_json_dumps(r)+"\n")
                    records.append(r)
                raw.flush()
                sr, sf = reduce_seed(records, levels, args.repeats, args.batch_size)
                rows.extend(sr)
                flips.extend(sf)
            print(f"Completed seed {seed}, shared batches {len(records)}", flush=True)
    summarize_intervention(out, rows, flips, levels, verified(audit, 40))


if __name__ == "__main__":
    main()
