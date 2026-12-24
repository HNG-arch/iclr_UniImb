"""CPU-only cohort verification, guard receipts, paired reports and fixed validation gates."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from uniimb_mp.stage5_metrics import digest, keyed, lines, metrics, paired, save, summarize, verify_pairs

E = "E_ema_ste"
CANDIDATES = ("sigmoid_sum", "sigmoid_mean", "softmax_sqrtk", "sigmoid_mean_sqrtk")


def read(path):
    return json.loads(path.read_text())


def receipt(folder):
    state = read(folder / "guard_state.json")
    assert state["outcome"] == "CHILD_EXITED" and state["cleanup_status"] == "clean", folder
    assert int((folder / "exit_code").read_text()) == state["guard_returncode"] == state["child_returncode"] == 0
    assert "OWN_GPU_BOUND" in (folder / "events.log").read_text()
    return dict(index=int((folder / "index").read_text()), command=read(folder / "command.json"),
                state_sha256=digest(folder / "guard_state.json"), events_sha256=digest(folder / "events.log"),
                **{k: state[k] for k in ("outcome", "cleanup_status", "guard_returncode", "child_returncode")})


def audit(out, tags, checks):
    guards = {tag: receipt(Path("guards") / tag) for tag in tags}
    assert guards and checks
    verified = []
    for obj in checks:
        assert obj["all_original_predictions_match"] and obj["checkpoint_hashes_unchanged"]
        for ck in obj["checkpoints"]:
            assert ck["before"] == ck["after"] and ck["replay_mismatches"] == 0
            verified.append(ck)
    data = dict(guards=guards, checkpoint_hashes_unchanged=True, all_original_predictions_match=True,
                replay_mismatches=0, checkpoints=verified)
    save(out / "verification.json", data)
    return guards


def training(folder, seeds, val_k=1):
    rows = keyed(folder / "runs.jsonl")
    assert sorted(rows) == list(seeds) == sorted(keyed(folder / "splits.jsonl"))
    config = read(folder / "config.json")
    assert config["args"]["val_eval_mode"] == ("shuffled_fixed_k" if val_k == 5 else "official")
    hist = {s: [] for s in seeds}
    for entry in lines(folder / "epochs.jsonl"):
        hist[entry["seed"]].append(entry)
    for s, r in rows.items():
        h = hist[s]
        assert [v["epoch"] for v in h] == list(range(1, r["stop_epoch"]+1))
        losses = np.array([v["val_losses"] for v in h])
        assert losses.shape == (len(h), val_k)
        np.testing.assert_allclose(losses.mean(1), [v["val_loss"] for v in h], rtol=0, atol=1e-11)
        np.testing.assert_allclose(losses.std(1), [v["val_loss_perm_std"] for v in h], rtol=0, atol=1e-11)
        best = min(h, key=lambda v: v["val_loss"])
        assert (best["epoch"], best["val_loss"], best["val_macro"]) == (r["best_epoch"],r["val_loss"],r["val_macro"])
        assert r["dropped_tail_graphs_per_epoch"] == (2 if config["dataset"] == "PTC_MR" else 0)
        m = metrics(r["truth"], r["pred"])
        assert abs(m["macro_f1"] - r["macro"]) < 1e-12 and abs(m["micro_f1"] - r["micro"]) < 1e-12
    return rows


def compare(left, right):
    assert [r["seed"] for r in left] == [r["seed"] for r in right]
    return {key: paired([100*(x[key]-y[key]) for x,y in zip(left,right)]) for key in
            ("macro_f1","micro_f1","head_micro_f1","tail_micro_f1","balanced_acc","recall_c0","recall_c1") if key in left[0]}


def report(path, title, groups, comparisons, extra, notes=()):
    fields = [k for k in ("macro_f1","micro_f1","head_micro_f1","tail_micro_f1","balanced_acc","recall_c0","recall_c1")
              if k in next(iter(groups.values()))[0]]
    table = {k:summarize(v, fields) for k,v in groups.items()}
    data = dict(metrics=table, per_seed=groups, comparisons_pp=comparisons, units="fractions except paired differences in pp", **extra)
    save(path.with_suffix(".json"), data)
    md = ["# "+title, "", "Percent, mean ± population SD across paired seeds.", "",
          "| Protocol | "+" | ".join(fields)+" |", "|"+"---|"*(len(fields)+1)]
    for name,row in table.items():
        md.append("| "+name+" | "+" | ".join(f"{v['mean']*100:.4f} ± {v['sd']*100:.4f}" for v in row.values())+" |")
    md += ["", "| Difference | Metric | Mean pp | W/T/L | Exact Wilcoxon p |", "|---|---|---|---|---|"]
    for name,columns in comparisons.items():
        for field, stat in columns.items():
            md.append(f"| {name} | {field} | {stat['mean']:.5f} | {stat['wins_ties_losses']} | {stat['wilcoxon_exact_p']:.7g} |")
    path.with_suffix(".md").write_text("\n".join(md+["",*notes])+"\n")


def check_shuffled(path, seeds, n):
    result = read(path / "summary.json")
    assert result["seeds"] == list(seeds) and result["matched_predictions"] == len(seeds)*20*n
    assert len(result["checkpoints"]) == len(seeds)
    return result


def cross_or_topo(out, src, prefix, topo=False):
    seeds = range(1,6)
    variants = ["A", E] if topo else ["A", E, E+"_softmax"]
    n = 889 if topo else (88 if prefix == "mutag" else 164)
    groups, comparisons, summaries, checks, tags = {}, {}, {}, [], []
    md = []
    for name in variants:
        tags.append(prefix+"_eval_"+name)
        if not topo:
            tags.append(prefix+"_train_"+name)
        d = src / name
        shuffled = check_shuffled(out / (name+"_shuffled"), seeds, n)
        checks.append(shuffled)
        runs = keyed(d/"runs.jsonl") if topo else training(d, seeds)
        assert sorted(runs) == list(seeds)
        official = []
        for row in shuffled["per_seed"]:
            r = runs[row["seed"]]
            m = {k[9:]:v for k,v in row.items() if k.startswith("official_")}
            assert abs(m["macro_f1"]-r["macro"]) < 1e-10 and abs(m["micro_f1"]-r["micro"]) < 1e-10
            if topo:
                for k in ("head_micro_f1","tail_micro_f1"):
                    assert abs(m[k]-r[k]) < 1e-10
            else:
                assert r["truth"].count(0) == (53 if n == 88 else 30)
            official.append(dict(seed=r["seed"], **m))
        groups[name+"_ordered"] = official
        groups[name+"_shuffled"] = shuffled["per_seed"]
        comparisons[name+"_ordered_minus_shuffled"] = compare(official,shuffled["per_seed"])
        details = {k:shuffled[k] for k in ("diff_vs_off","any_flip_within_20perms","matched_predictions")}
        details.update(training=summarize(list(runs.values()),["same_sign_ratio","best_epoch"]))
        md.append(f"- {name} had {details['diff_vs_off']} differences in {details['matched_predictions']} aligned predictions.")
        if name != "A":
            comparisons[name+"_shuffled_minus_A_shuffled"] = compare(shuffled["per_seed"], groups["A_shuffled"])
        if not topo:
            details["pairing"] = verify_pairs(src/"A", d, seeds)
            if name != "A":
                beta = read(out/"beta_check"/name/"summary.json")
                assert beta["seeds"] == list(seeds)
                checks.append(beta)
                details["beta_check"] = beta
                md.append(f"- {name} prototype ON minus OFF Macro-F1 was {beta['macro_f1']['mean']:+.4f} pp. "
                          f"{beta['helped']} corrections and {beta['hurt']} regressions.")
            if name in ("A",E):
                suite = read(out / f"stability_{name}.json")
                assert [r["seed"] for r in suite] == list(seeds)
                for r in suite:
                    assert r["test_1_permutation"]["num_permutations"] == 20
                    assert r["test_4_repeat_100"]["num_repeats"] == 100
                    assert set(r["test_3a_batch_size_full_unpadded"]["results"]) == {"1","8","16","32","64"}
        summaries[name] = details
    if topo:
        assert read(out/"A_test.json") == read(out/(E+"_test.json"))
    if prefix=="ptc":
        md.append("- All variants dropped two shuffled training entries per epoch (2/162). No validation or test entries were dropped.")
    guards = audit(out, tags, checks)
    report(out / ("paired_topo_5seed" if topo else "paired_5seed"), "Topology" if topo else out.name,
           groups, comparisons, dict(models=summaries, guards=guards), md)


def invariance(out, old):
    folder = out/"E_ema_ste_valshuf_check"
    seeds = range(1,6)
    new = training(folder,seeds,5)
    ref = keyed(old/E/"runs.jsonl")
    check = verify_pairs(old/E, folder, seeds)
    matches = [s for s in seeds if all(new[s][key] == ref[s][key] for key in ("best_epoch","macro","micro","pred"))]
    save(out/"invariance.json", dict(check, exact_seeds=matches, extend_to_20=len(matches)!=5))
    return len(matches) == 5


def fairness(out, old):
    seeds = range(1,21)
    folder = out/"A_valshuf"
    new = training(folder,seeds,5)
    match = verify_pairs(old/"A", folder,seeds)
    old_a, old_e = [keyed(old/name/"runs.jsonl") for name in ("A", E)]
    shuf = check_shuffled(out/"A_valshuf_testshuf", seeds, 513)
    def ordered(records):
        return [dict(seed=s,**metrics(records[s]["truth"],records[s]["pred"])) for s in seeds]
    def historical():
        # Recompute from aligned labels for the same recall and balanced-accuracy definitions.
        all_scores = {s:[] for s in seeds}
        for r in lines(old/"A_shuffled/permutations.jsonl"):
            s = r["seed"]
            all_scores[s].append(metrics(old_a[s]["truth"],r["pred_aligned"]))
        assert all(len(v)==20 for v in all_scores.values())
        return [dict(seed=s, **{k:float(np.mean([r[k] for r in v])) for k in v[0]}) for s,v in all_scores.items()]
    groups = dict(A_oo=ordered(old_a), A_os=historical(), A_so=ordered(new), A_ss=shuf["per_seed"], E_reference=ordered(old_e))
    tags = ["fair_A", "fair_E", "fair_eval"]
    same = invariance(out,old)
    if not same:
        extra = out/"E_ema_ste_valshuf_extra"
        verify_pairs(old/E, extra, range(6,21))
        e = keyed(out/"E_ema_ste_valshuf_check/runs.jsonl")
        e.update(training(extra,range(6,21),5))
        groups["E_valshuf"] = ordered(e)
        tags.append("fair_E_extra")
    pairs = {a+"_minus_"+b:compare(groups[a],groups[b]) for a,b in
             [("A_os","A_oo"), ("A_so","A_oo"), ("A_ss","A_so"), ("A_ss","A_oo"),
              ("A_ss","A_os"),("A_ss","E_reference"),("A_os","E_reference")]}
    if not same:
        pairs["A_ss_minus_E_valshuf"] = compare(groups["A_ss"],groups["E_valshuf"])
    epochs = [dict(seed=s, official=old_a[s]["best_epoch"], shuffled=new[s]["best_epoch"]) for s in seeds]
    guards = audit(out,tags,[shuf])
    notes = ["The first letter denotes validation order and the second denotes test order. o = ordered, s = shuffled.",
             f"E matched on {len(read(out/'invariance.json')['exact_seeds'])}/5 seeds. E_reference uses Stage 3b.",
             "", "| Seed | Ordered best epoch | Shuffled best epoch |","|---|---|---|"]
    notes += [f"| {r['seed']} | {r['official']} | {r['shuffled']} |" for r in epochs]
    report(out/"val_shuffle_2x2_summary","PROTEINS validation order",groups,pairs,
           dict(best_epoch=epochs, pairing=match, invariance=read(out/"invariance.json"), guards=guards),notes)


def screen_sources(out):
    return {name: out/name if name != "sigmoid_sum" else out.parent/"val_shuffle_2x2/E_ema_ste_valshuf_check"
            for name in CANDIDATES}


def validation_gate(out):
    sources = screen_sources(out)
    baseline = sources["sigmoid_sum"]
    data = {}
    for name, folder in sources.items():
        cfg = read(folder/"config.json")
        assert cfg["resolved_config"]["proto_agg"] == name and cfg["resolved_config"]["ema_train_read"] == "ste_blend"
        assert cfg["args"]["val_eval_mode"] == "shuffled_fixed_k" and cfg["args"]["val_num_perms"] == 5
        assert cfg["seeds"] == (list(range(1,6)) if folder == baseline else [1,2,3])
        best = {}
        for r in lines(folder/"epochs.jsonl"):
            s = r["seed"]
            if s in (1,2,3) and (s not in best or r["val_loss"] < best[s]["val_loss"]):
                best[s] = {key:r[key] for key in ("seed","epoch","val_loss","val_macro")}
        assert sorted(best) == [1,2,3]
        data[name] = dict(best_val_loss=float(np.mean([r["val_loss"] for r in best.values()])),
                          val_macro=float(np.mean([r["val_macro"] for r in best.values()])), per_seed=list(best.values()))
    for row in data.values():
        row["gate1"] = (row["best_val_loss"] < data["sigmoid_sum"]["best_val_loss"] or
                        row["val_macro"] > data["sigmoid_sum"]["val_macro"])
    return data


def screen(out):
    gates = read(out/"validation_gate.json")
    assert gates == validation_gate(out)
    checks, tags = [], ["fair_E"]
    sources = screen_sources(out)
    passing = []
    for name,d in sources.items():
        tags.append("norm_eval_"+name)
        if name != "sigmoid_sum":
            tags.append("norm_"+name)
        r = training(d,range(1,6 if name=="sigmoid_sum" else 4),5)
        check = verify_pairs(sources["sigmoid_sum"],d,[1,2,3])
        beta = read(out/"beta_check"/name/"summary.json")
        assert beta["seeds"] == [1,2,3]
        checks.append(beta)
        rows = [metrics(r[s]["truth"],r[s]["pred"]) for s in (1,2,3)]
        for j,row in enumerate(gates[name]["per_seed"]):
            assert row["epoch"] == r[row["seed"]]["best_epoch"]
            row.update(rows[j], proto_ratio_on=beta["per_seed"][j]["proto_ratio_on"],
                       delta_macro_pp=beta["per_seed"][j]["delta_macro_pp"])
        ratio, gain = beta["proto_ratio_on"],beta["macro_f1"]["mean"]
        gates[name].update(pairing=check, test_macro=float(np.mean([x["macro_f1"] for x in rows])),
            test_micro=float(np.mean([x["micro_f1"] for x in rows])),
            balanced_acc=float(np.mean([x["balanced_acc"] for x in rows])),
            proto_ratio_on=ratio, delta_macro_pp=gain, gate2=ratio >= .15 and gain > .30)
        if gates[name]["gate1"] and gates[name]["gate2"]:
            passing.append(name)
    guards = audit(out,tags,checks)
    conclusion = ("Independent confirmation on seeds 4–10 requires review." if passing else
                  "Keep sigmoid_sum as the primary method. No candidate passed both gates.")
    save(out/"norm_agg_screen_summary.json", dict(candidates=gates, passed=passing, decision=conclusion,
         gate1_sha256=digest(out/"validation_gate.json"),guards=guards, confirmation_run=False))
    fields = ["best_val_loss","val_macro","test_macro","test_micro","balanced_acc","proto_ratio_on","delta_macro_pp","gate1","gate2"]
    md = ["# PROTEINS screen on seeds 1–3", "", "Scores are fractions. Prototype gain is in percentage points.", "",
          "| Method | "+" | ".join(fields)+" |", "|"+"---|"*(len(fields)+1)]
    for name,row in gates.items():
        md.append("| "+name+" | "+" | ".join(str(row[k]) if isinstance(row[k],bool) else f"{row[k]:.6f}" for k in fields)+" |")
    (out/"norm_agg_screen_summary.md").write_text("\n".join(md+["", conclusion,""]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["wave_a","wave_b","invariance","gate1"])
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--topology", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    out = args.output
    val, norm = out/"val_shuffle_2x2", out/"norm_agg_screen"
    if args.mode == "wave_a":
        h = out/"homophily_intervention"
        result = read(h/"summary.json")
        assert len(result["checkpoints"]) == 40 and all(m["targets"]==1600 for m in result["models"].values())
        assert sum(1 for _ in lines(h/"interventions.jsonl")) == 40000
        result["guard_receipt"] = audit(h, ["homophily"], [result])
        save(h/"summary.json", result)
        cross_or_topo(out/"topology_5seed_shuffled",args.topology,"topo",True)
        cross_or_topo(out/"cross_dataset/MUTAG",out/"cross_dataset/MUTAG","mutag")
    elif args.mode == "invariance":
        print("match" if invariance(val,args.old) else "extend")
    elif args.mode == "gate1":
        save(norm/"validation_gate.json",validation_gate(norm))
    else:
        fairness(val,args.old)
        cross_or_topo(out/"cross_dataset/PTC_MR",out/"cross_dataset/PTC_MR","ptc")
        screen(norm)


if __name__ == "__main__":
    main()
