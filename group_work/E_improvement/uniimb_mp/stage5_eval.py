"""Verified checkpoint replay, permutation experiments, branch ablations and stability."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from uniimb_mp.data_utils import load_tu_dataset_local, resolve_device_strict, strict_json_dumps
from uniimb_mp.eval_stability import load_checkpoint_and_model, predict_ordered, run_stability_suite
from uniimb_mp.stage5_metrics import digest, keyed, metrics, paired, save, summarize, write_csv


@contextmanager
def replay(path, seed, row, dataset, device, audit):
    before = digest(path)
    ck, args, cfg, model, bias = load_checkpoint_and_model(path, device)
    assert ck["seed"] == seed == row["seed"] and not cfg["eval_pertu"]
    assert ck["best_epoch"] == row["best_epoch"] and ck["init_fingerprint"] == row["init_fingerprint"]
    ids = ck["split"]["test"]
    graphs = [dataset[i] for i in ids]
    assert len(set(ids)) == len(ids)
    def predict(batch):
        return predict_ordered(model, batch, args.batch_size, args.n_class, device, bias,
                               pad_to_batch_size=cfg["memory_mode"] == "batch")
    official = predict(graphs)
    assert official[2].tolist() == row["truth"]
    differences = int(np.count_nonzero(official[1] != row["pred"]))
    assert differences == 0, (path, "replay", differences)
    yield ck, model, bias, graphs, official, predict
    after = digest(path)
    assert before == after, path
    audit.append(dict(seed=seed, checkpoint=str(path), before=before, after=after, replay_mismatches=differences))


def verified(audit, count):
    assert len(audit) == count and len({r["checkpoint"] for r in audit}) == count
    assert all(r["before"] == r["after"] and r["replay_mismatches"] == 0 for r in audit)
    return dict(checkpoint_hashes_unchanged=True, all_original_predictions_match=True,
                replay_mismatches=0, checkpoints=audit)


def permutations(seed, graphs, official, predict, head, fp):
    y, ref = official[2], official[1]
    rng = np.random.default_rng(2026)
    rows, predictions = [], []
    for rep in range(20):
        order = rng.permutation(len(graphs))
        _, pred, truth, _, _ = predict([graphs[i] for i in order])
        assert np.array_equal(truth, y[order])
        aligned = pred[np.argsort(order)]
        values = metrics(y, aligned, head)
        fp.write(strict_json_dumps(dict(seed=seed, permutation_index=rep, positions=order.tolist(),
                                       pred_aligned=aligned.tolist(), correct=int((aligned == y).sum()), **values)) + "\n")
        predictions.append(aligned)
        rows.append(values)
    stack = np.array(predictions)
    means = summarize(rows, rows[0])
    return dict(seed=seed, **{k: v["mean"] for k, v in means.items()},
                **{"perm_sd_" + k: v["sd"] for k, v in means.items()},
                **{"official_" + k: v for k, v in metrics(y, ref, head).items()},
                diff_vs_off=int((stack != ref).sum()), matched_predictions=int(stack.size),
                any_flip_within_20perms=int((stack != stack[:1]).any(0).sum()),
                any_flip_including_official=int((stack != ref).any(0).sum()))


def counterfactual(seed, model, graphs, predict, official, ids):
    gate = model.DBP.balopt.beta
    with torch.no_grad():
        original = gate.clone()
        try:
            gate.fill_(-1e9)
            off = predict(graphs)
        finally:
            gate.copy_(original)
    y = official[2]
    assert np.array_equal(y, off[2])
    on_m, off_m = metrics(y, official[1]), metrics(y, off[1])
    assert off[4]["eval_proto_to_x_norm_ratio_mean"] == 0
    changed = official[1] != off[1]
    row = dict(seed=seed, changed=int(changed.sum()), helped=int((changed & (official[1] == y)).sum()),
               hurt=int((changed & (off[1] == y)).sum()), proto_ratio_on=official[4]["eval_proto_to_x_norm_ratio_mean"],
               proto_ratio_off=0.0, replay_mismatches=0)
    for name in ("macro", "micro"):
        key = name + "_f1"
        row[name + "_on_pct"] = 100 * on_m[key]
        row[name + "_off_pct"] = 100 * off_m[key]
        row["delta_" + name + "_pp"] = 100 * (on_m[key] - off_m[key])
    probs_on = official[0][:, 1].tolist() if official[0].shape[1] == 2 else official[0].tolist()
    probs_off = off[0][:, 1].tolist() if off[0].shape[1] == 2 else off[0].tolist()
    return row, dict(row, graph_ids=ids, truth=y.tolist(), pred_on=official[1].tolist(), pred_off=off[1].tolist(),
                     prob_class1_on=probs_on, prob_class1_off=probs_off)


def evaluate(args):
    src, out = args.source, args.output_dir
    device = resolve_device_strict(args.device)
    records = keyed(src / "runs.jsonl")
    seeds = sorted(records) if not args.screen else [1, 2, 3]
    cfg_file = src / "config.json"
    skip_lappe = bool(args.skip_lappe)
    if not skip_lappe and cfg_file.exists():
        import json as _json
        cfg_meta = _json.loads(cfg_file.read_text(encoding="utf-8"))
        skip_lappe = bool(cfg_meta.get("args", {}).get("memory_error", False))
    dataset, _, _ = load_tu_dataset_local(
        args.dataset, pos_enc_dim=args.pos_enc, data_root=args.data_root, skip_lappe=skip_lappe
    )
    audit, stability, shuffled, beta, raw = [], [], [], [], []
    shuf = out / (args.name + "_shuffled" if not args.fairness else "A_valshuf_testshuf")
    if not args.screen:
        shuf.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        path = src / "checkpoints" / f"best_seed{seed}.pt"
        with replay(path, seed, records[seed], dataset, device, audit) as (ck, model, bias, graphs, official, predict):
            split = ck["split"]
            assert ck["args"]["dataset"] == args.dataset and int(ck["args"]["pos_enc"]) == int(args.pos_enc)
            assert len(graphs) == len(split["test"]) and len(graphs) > 0
            if args.topology:
                head = np.asarray([int(g.num_nodes) > split["boundary_size"] for g in graphs])
                if seed == seeds[0]:
                    save(out / (args.name + "_test.json"), dict(test=split["test"], head=head.tolist(),
                         truth=official[2].tolist(), boundary_size=split["boundary_size"]))
            else:
                assert split == keyed(src / "splits.jsonl")[seed]
                head = None
            if not args.screen:
                with (shuf / "permutations.jsonl").open("w" if seed == seeds[0] else "a") as fp:
                    shuffled.append(permutations(seed, graphs, official, predict, head, fp))
            if args.beta:
                row, record = counterfactual(seed, model, graphs, predict, official, split["test"])
                beta.append(row)
                raw.append(record)
            if args.stability:
                suite = run_stability_suite(path, data_root=args.data_root, device=device, control_label=args.name)
                assert abs(suite["test_1_permutation"]["official_order_macro_f1"]-records[seed]["macro"]) < 1e-10
                stability.append(suite)
        print(f"Verified {args.name} seed {seed}", flush=True)
    checks = verified(audit, len(seeds))
    if stability:
        save(out / f"stability_{args.name}.json", stability)
    if shuffled:
        write_csv(shuf / "seeds.csv", shuffled)
        totals = {k: sum(r[k] for r in shuffled) for k in
                  ("diff_vs_off", "matched_predictions", "any_flip_within_20perms", "any_flip_including_official")}
        fields = [k for k in shuffled[0] if k != "seed" and k not in totals]
        save(shuf / "summary.json", dict(checks, seeds=seeds, num_permutations=20, per_seed=shuffled,
                                          metrics=summarize(shuffled, fields), **totals))
    if beta:
        folder = out / "beta_check" / args.name
        write_csv(folder / "seeds.csv", beta)
        (folder / "predictions.jsonl").write_text("".join(strict_json_dumps(r) + "\n" for r in raw))
        save(folder / "summary.json", dict(checks, seeds=seeds, beta=-1e9, per_seed=beta,
             proto_ratio_on=float(np.mean([r["proto_ratio_on"] for r in beta])),
             macro_f1=paired([r["delta_macro_pp"] for r in beta]), micro_f1=paired([r["delta_micro_pp"] for r in beta]),
             **{k: sum(r[k] for r in beta) for k in ("changed", "helped", "hurt")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "output_dir", "data_root"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--dataset", default="PROTEINS")
    p.add_argument("--name", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--pos_enc", type=int, default=1)
    for flag in ("beta", "topology", "stability", "fairness", "screen", "skip_lappe"):
        p.add_argument("--" + flag, action="store_true")
    evaluate(p.parse_args())
