"""Multi-GPU, resume-safe benchmark runner & summarizer for Table 2 (class) & Table 3 (topology).

Runs official-order control (A -> A_ordered & 20-perm A_shuffled), double-shuffled control
(A_valshuf -> A_ss), and UniImb-MP (E_ema_ste) across the remaining main-table TU datasets
(DD, IMDB-MULTI, REDDIT-BINARY, COLLAB, NCI1) using exact official Class.sh / Topology.sh
hyperparameters (with DD majority/minority quota fix matching Paper Table 9).

Example on a dual-RTX-4090 server:
    nohup python3 group_work/E_improvement/uniimb_mp/run_full_table23_audit.py \\
        --gpus 0,1 --seeds 1-5 --tasks class,topology \\
        > table23_audit.log 2>&1 &
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import queue
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from uniimb_mp.data_utils import strict_json_dumps

# Exact official hyperparameters from Class.sh, Topology.sh, and parse.py (default pos_enc=3)
TABLE23_CONFIGS: Dict[str, Dict[str, Dict[str, object]]] = {
    "class": {
        "DD": dict(
            num_train=300, num_val=300, imb_ratio=0.1, batch_size=64,
            Prototypes=16, TopK_1=32, TopK_2=8, pos_enc=16, Pertu=1, memory_error=True,
        ),
        "IMDB-MULTI": dict(
            num_train=375, num_val=50, imb_ratio=100.0, batch_size=32,
            Prototypes=32, TopK_1=16, TopK_2=8, pos_enc=8, Pertu=0, memory_error=False,
        ),
        "REDDIT-BINARY": dict(
            num_train=500, num_val=500, imb_ratio=0.1, batch_size=64,
            Prototypes=32, TopK_1=32, TopK_2=16, pos_enc=3, Pertu=1, memory_error=True,
        ),
        "COLLAB": dict(
            num_train=1250, num_val=166, imb_ratio=100.0, batch_size=64,
            Prototypes=32, TopK_1=32, TopK_2=16, pos_enc=3, Pertu=0, memory_error=True,
        ),
        "NCI1": dict(
            num_train=1000, num_val=1000, imb_ratio=0.1, batch_size=64,
            Prototypes=32, TopK_1=32, TopK_2=16, pos_enc=3, Pertu=1, memory_error=False,
        ),
    },
    "topology": {
        "PROTEINS": dict(
            batch_size=32, Prototypes=16, TopK_1=32, TopK_2=8,
            pos_enc=1, Pertu=1, memory_error=True, split_mode="high",
        ),
        "DD": dict(
            batch_size=64, Prototypes=16, TopK_1=32, TopK_2=8,
            pos_enc=16, Pertu=1, memory_error=True, split_mode="high",
        ),
        "IMDB-MULTI": dict(
            batch_size=32, Prototypes=16, TopK_1=32, TopK_2=8,
            pos_enc=16, Pertu=0, memory_error=True, split_mode="high",
        ),
        "COLLAB": dict(
            batch_size=128, Prototypes=32, TopK_1=64, TopK_2=16,
            pos_enc=32, Pertu=0, memory_error=True, split_mode="high",
        ),
        "REDDIT-BINARY": dict(
            batch_size=64, Prototypes=32, TopK_1=32, TopK_2=16,
            pos_enc=3, Pertu=1, memory_error=True, split_mode="high",
        ),
        "NCI1": dict(
            batch_size=64, Prototypes=32, TopK_1=64, TopK_2=16,
            pos_enc=3, Pertu=1, memory_error=False, split_mode="high",
        ),
    },
}

# Reference numbers from original paper Table 2 (class) and Table 3 (topology), Macro-F1 (%)
PAPER_REFERENCE: Dict[str, Dict[str, Tuple[str, float, float]]] = {
    "class": {
        "DD": ("ImbGNN", 46.06, 46.63),
        "NCI1": ("ImbGNN", 65.48, 68.30),
        "REDDIT-BINARY": ("G²GNN", 68.39, 76.24),
        "COLLAB": ("GraphCL-up", 64.57, 75.73),
        "IMDB-MULTI": ("GraphCL-up", 23.62, 33.45),
    },
    "topology": {
        "PROTEINS": ("SOLT-GNN", 70.70, 71.32),
        "DD": ("ImbGNN", 68.67, 74.49),
        "NCI1": ("GraphCL", 63.62, 64.99),
        "REDDIT-BINARY": ("InfoGraph", 69.56, 77.14),
        "COLLAB": ("TopoImb", 65.65, 73.51),
        "IMDB-MULTI": ("SOLT-GNN", 33.55, 40.45),
    },
}

DEFAULT_DATASETS_BY_TASK: Dict[str, List[str]] = {
    "class": ["DD", "IMDB-MULTI", "REDDIT-BINARY", "COLLAB", "NCI1"],
    "topology": ["PROTEINS", "DD", "IMDB-MULTI", "COLLAB", "REDDIT-BINARY", "NCI1"],
}


def build_train_and_eval_cmds(
    task: str,
    dataset: str,
    model_tag: str,
    *,
    seeds: str,
    epochs: int,
    early_stopping: int,
    data_root: Path,
    output_root: Path,
    device: str,
    py_exe: str = sys.executable,
) -> Tuple[List[str], List[str], Path, Path]:
    """Build exact training and 20-permutation replay commands for one (task, dataset, model_tag)."""
    cfg = TABLE23_CONFIGS[task][dataset]
    base_dir = output_root / task / dataset
    train_dir = base_dir / model_tag
    eval_out = base_dir / "eval"

    if task == "class":
        script = str(THIS_DIR / "run_class_experiment.py")
        train_cmd = [
            py_exe, script,
            "--dataset", dataset,
            "--data_root", str(data_root),
            "--splits_source", "none",
            "--output_dir", str(train_dir),
            "--seeds", seeds,
            "--epochs", str(epochs),
            "--early_stopping", str(early_stopping),
            "--num_train", str(cfg["num_train"]),
            "--num_val", str(cfg["num_val"]),
            "--imb_ratio", str(cfg["imb_ratio"]),
            "--batch_size", str(cfg["batch_size"]),
            "--head", "4",
            "--Prototypes", str(cfg["Prototypes"]),
            "--TopK_1", str(cfg["TopK_1"]),
            "--TopK_2", str(cfg["TopK_2"]),
            "--pos_enc", str(cfg["pos_enc"]),
            "--Pertu", str(cfg["Pertu"]),
            "--train_pad_mode", "drop_short_tail",
            "--device", device,
            "--overwrite",
        ]
    else:
        script = str(THIS_DIR / "run_topology_experiment.py")
        split_file = data_root / dataset / f"split_{cfg['split_mode']}.pt"
        train_cmd = [
            py_exe, script,
            "--dataset", dataset,
            "--data_root", str(data_root),
            "--split_mode", str(cfg["split_mode"]),
            "--split_file", str(split_file),
            "--output_dir", str(train_dir),
            "--seeds", seeds,
            "--epochs", str(epochs),
            "--early_stopping", str(early_stopping),
            "--batch_size", str(cfg["batch_size"]),
            "--head", "4",
            "--Prototypes", str(cfg["Prototypes"]),
            "--TopK_1", str(cfg["TopK_1"]),
            "--TopK_2", str(cfg["TopK_2"]),
            "--pos_enc", str(cfg["pos_enc"]),
            "--Pertu", str(cfg["Pertu"]),
            "--train_pad_mode", "drop_short_tail",
            "--device", device,
            "--overwrite",
        ]

    if cfg["memory_error"]:
        train_cmd.append("--memory_error")
    else:
        train_cmd.append("--no_memory_error")

    if model_tag == "A":
        train_cmd.extend(["--variant", "A", "--val_eval_mode", "official"])
    elif model_tag == "A_valshuf":
        train_cmd.extend(["--variant", "A", "--val_eval_mode", "shuffled_fixed_k", "--val_num_perms", "5"])
    elif model_tag == "E_ema_ste":
        train_cmd.extend(["--variant", "E_ema", "--ema_train_read", "ste_blend", "--val_eval_mode", "official"])
    else:
        raise ValueError(f"Unknown model_tag: {model_tag}")

    eval_cmd = [
        py_exe, str(THIS_DIR / "stage5_eval.py"),
        "--source", str(train_dir),
        "--output_dir", str(eval_out),
        "--data_root", str(data_root),
        "--dataset", dataset,
        "--name", model_tag,
        "--pos_enc", str(cfg["pos_enc"]),
        "--device", device,
    ]
    if task == "topology":
        eval_cmd.append("--topology")
    if cfg["memory_error"]:
        eval_cmd.append("--skip_lappe")
    if model_tag == "A_valshuf":
        eval_cmd.append("--fairness")
    if model_tag == "E_ema_ste":
        eval_cmd.append("--beta")

    eval_summary = (
        eval_out / "A_valshuf_testshuf" / "summary.json"
        if model_tag == "A_valshuf"
        else eval_out / f"{model_tag}_shuffled" / "summary.json"
    )
    return train_cmd, eval_cmd, train_dir / "summary.json", eval_summary


def preprepare_datasets_and_splits(task_datasets: Dict[str, List[str]], data_root: Path) -> None:
    """Download/preprocess datasets & topology split files sequentially before parallel GPU runs."""
    from uniimb_mp.data_utils import load_tu_dataset_local
    from uniimb_mp.run_topology_experiment import load_or_create_topology_split

    seen_ds = set()
    for task, datasets in task_datasets.items():
        for ds in datasets:
            cfg = TABLE23_CONFIGS[task][ds]
            key = (ds, int(cfg["pos_enc"]), bool(cfg["memory_error"]))
            if key not in seen_ds:
                print(
                    f"[PREPREP] Loading {ds} (pos_enc={key[1]}, skip_lappe={key[2]})...",
                    flush=True,
                )
                dataset_obj, n_feat, n_class = load_tu_dataset_local(
                    ds, pos_enc_dim=key[1], data_root=data_root, skip_lappe=key[2]
                )
                print(f"[PREPREP] Ready: {ds} len={len(dataset_obj)} n_feat={n_feat} n_class={n_class}", flush=True)
                seen_ds.add(key)
            if task == "topology":
                split_file = data_root / ds / f"split_{cfg['split_mode']}.pt"
                if not split_file.exists():
                    dataset_obj, _, _ = load_tu_dataset_local(
                        ds, pos_enc_dim=int(cfg["pos_enc"]), data_root=data_root, skip_lappe=bool(cfg["memory_error"])
                    )
                    load_or_create_topology_split(dataset_obj, split_file, str(cfg["split_mode"]))
                    print(f"[PREPREP] Created topology split: {split_file}", flush=True)


def run_job(
    job: Tuple[str, str, str],
    gpu_id: str,
    *,
    seeds: str,
    epochs: int,
    early_stopping: int,
    data_root: Path,
    output_root: Path,
    dry_run: bool,
) -> Dict[str, object]:
    task, ds, model_tag = job
    device = f"cuda:{gpu_id}" if gpu_id != "cpu" else "cpu"
    train_cmd, eval_cmd, train_sum, eval_sum = build_train_and_eval_cmds(
        task, ds, model_tag,
        seeds=seeds, epochs=epochs, early_stopping=early_stopping,
        data_root=data_root, output_root=output_root, device=device,
    )
    label = f"{task}/{ds}/{model_tag}@{device}"
    t0 = time.time()

    if dry_run:
        print(f"[DRY-RUN {label}]\n  TRAIN: {' '.join(train_cmd)}\n  EVAL:  {' '.join(eval_cmd)}", flush=True)
        return {"job": label, "status": "dry_run", "elapsed_sec": 0.0}

    log_dir = output_root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{task}_{ds}_{model_tag}.log"

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with log_path.open("a", encoding="utf-8") as lf:
        if train_sum.exists():
            print(f"[SKIP TRAIN] {label} (exists: {train_sum})", flush=True)
        else:
            print(f"[START TRAIN] {label}", flush=True)
            lf.write(f"\n=== TRAIN {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n{' '.join(train_cmd)}\n")
            lf.flush()
            subprocess.run(train_cmd, cwd=str(REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

        if eval_sum.exists():
            print(f"[SKIP EVAL] {label} (exists: {eval_sum})", flush=True)
        else:
            print(f"[START EVAL] {label}", flush=True)
            lf.write(f"\n=== EVAL {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n{' '.join(eval_cmd)}\n")
            lf.flush()
            subprocess.run(eval_cmd, cwd=str(REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

    elapsed = round(time.time() - t0, 1)
    print(f"[DONE] {label} ({elapsed}s)", flush=True)
    return {"job": label, "status": "ok", "elapsed_sec": elapsed}


def _read_runs_same_sign_and_inactive(runs_jsonl: Path) -> Tuple[float | None, float | None]:
    if not runs_jsonl.exists():
        return None, None
    rows = [json.loads(l) for l in runs_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return None, None
    ss = float(np.mean([r["same_sign_ratio"] * 100.0 for r in rows]))
    inact_vals = []
    for r in rows:
        act = r.get("best_diag", {}).get("activation", {})
        if "inactive_prototypes_per_head" in act:
            inact_vals.append(sum(int(v) for v in act["inactive_prototypes_per_head"]))
    inact = float(np.mean(inact_vals)) if inact_vals else None
    return ss, inact


def summarize_results(output_root: Path, task_datasets: Dict[str, List[str]]) -> Path:
    """Aggregate all completed runs into JSON, CSV, and a report-ready Markdown table."""
    rows: List[dict] = []
    for task, datasets in task_datasets.items():
        for ds in datasets:
            base = output_root / task / ds
            ref_name, ref_base, ref_uni = PAPER_REFERENCE[task][ds]
            rec: Dict[str, object] = {
                "task": task,
                "dataset": ds,
                "paper_best_baseline_name": ref_name,
                "paper_best_baseline_f1": ref_base,
                "paper_uniimb_f1": ref_uni,
            }
            p_a_shuf = base / "eval" / "A_shuffled" / "summary.json"
            if p_a_shuf.exists():
                d = json.loads(p_a_shuf.read_text(encoding="utf-8"))
                rec["n_seeds"] = len(d["seeds"])
                rec["A_ordered_macro_pct"] = round(d["metrics"]["official_macro_f1"]["mean"] * 100.0, 2)
                rec["A_ordered_macro_sd"] = round(d["metrics"]["official_macro_f1"]["sd"] * 100.0, 2)
                rec["A_os_macro_pct"] = round(d["metrics"]["macro_f1"]["mean"] * 100.0, 2)
                rec["A_os_macro_sd"] = round(d["metrics"]["macro_f1"]["sd"] * 100.0, 2)
                rec["A_flip_pct"] = round(d["diff_vs_off"] / max(d["matched_predictions"], 1) * 100.0, 2)
                rec["A_diff_vs_off"] = int(d["diff_vs_off"])
                rec["A_matched_preds"] = int(d["matched_predictions"])
            ss_a, inact_a = _read_runs_same_sign_and_inactive(base / "A" / "runs.jsonl")
            if ss_a is not None:
                rec["A_same_sign_pct"] = round(ss_a, 1)
                rec["A_inactive_slots"] = round(inact_a, 2) if inact_a is not None else None

            p_ass = base / "eval" / "A_valshuf_testshuf" / "summary.json"
            if p_ass.exists():
                d = json.loads(p_ass.read_text(encoding="utf-8"))
                rec["A_ss_macro_pct"] = round(d["metrics"]["macro_f1"]["mean"] * 100.0, 2)
                rec["A_ss_macro_sd"] = round(d["metrics"]["macro_f1"]["sd"] * 100.0, 2)
                if "A_ordered_macro_pct" in rec:
                    rec["drop_oo_to_ss_pp"] = round(rec["A_ss_macro_pct"] - rec["A_ordered_macro_pct"], 2)

            p_e = base / "eval" / "E_ema_ste_shuffled" / "summary.json"
            if p_e.exists():
                d = json.loads(p_e.read_text(encoding="utf-8"))
                rec["MP_macro_pct"] = round(d["metrics"]["macro_f1"]["mean"] * 100.0, 2)
                rec["MP_macro_sd"] = round(d["metrics"]["macro_f1"]["sd"] * 100.0, 2)
                rec["MP_flip_pct"] = round(d["diff_vs_off"] / max(d["matched_predictions"], 1) * 100.0, 2)
                rec["MP_diff_vs_off"] = int(d["diff_vs_off"])
            ss_e, inact_e = _read_runs_same_sign_and_inactive(base / "E_ema_ste" / "runs.jsonl")
            if ss_e is not None:
                rec["MP_same_sign_pct"] = round(ss_e, 1)
                rec["MP_inactive_slots"] = round(inact_e, 2) if inact_e is not None else None

            p_beta = base / "eval" / "beta_check" / "E_ema_ste" / "summary.json"
            if p_beta.exists():
                db = json.loads(p_beta.read_text(encoding="utf-8"))
                rec["MP_beta_drop_pp"] = round(db["macro_f1"]["mean"], 2)

            rows.append(rec)

    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "table23_audit_summary.json"
    json_path.write_text(strict_json_dumps(rows, indent=2) + "\n", encoding="utf-8")

    all_keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in all_keys:
                all_keys.append(k)
    csv_path = output_root / "table23_audit_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(rows)

    def fmt(val, sd=None):
        if val is None:
            return "—"
        if sd is not None:
            return f"{val:.2f} ± {sd:.2f}"
        return f"{val:.2f}"

    md_lines = ["# Table 2 & Table 3 真实打乱评测与 UniImb-MP 汇总\n"]
    for task_key, title in (("class", "表 2：类别不平衡（Macro-F1，%）"), ("topology", "表 3：拓扑不平衡（Macro-F1，%）")):
        sub = [r for r in rows if r["task"] == task_key]
        if not sub:
            continue
        md_lines.append(f"## {title}\n")
        md_lines.append("| 数据集 | 原文最强基线 | 原文 UniImb | 实测原序 A | 仅打乱测试 A | 双打乱 A_ss | UniImb-MP | A 改判率 | A 空转轮次 | MP 改判率 |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sub:
            base_s = f"{r['paper_best_baseline_f1']:.2f} ({r['paper_best_baseline_name']})"
            a_oo = fmt(r.get("A_ordered_macro_pct"), r.get("A_ordered_macro_sd"))
            a_os = fmt(r.get("A_os_macro_pct"), r.get("A_os_macro_sd"))
            a_ss = fmt(r.get("A_ss_macro_pct"), r.get("A_ss_macro_sd"))
            mp = fmt(r.get("MP_macro_pct"), r.get("MP_macro_sd"))
            fl_a = f"{r['A_flip_pct']:.2f}%" if "A_flip_pct" in r else "—"
            ss_a = f"{r['A_same_sign_pct']:.1f}%" if "A_same_sign_pct" in r else "—"
            fl_e = f"{r['MP_flip_pct']:.2f}%" if "MP_flip_pct" in r else "—"
            md_lines.append(
                f"| {r['dataset']} | {base_s} | {r['paper_uniimb_f1']:.2f} | {a_oo} | {a_os} | {a_ss} | {mp} | {fl_a} | {ss_a} | {fl_e} |"
            )
        md_lines.append("")

    md_path = output_root / "table23_audit_summary.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Summary written to:\n  {json_path}\n  {csv_path}\n  {md_path}", flush=True)
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-GPU Table 2 & Table 3 audit launcher for UniImb-MP")
    parser.add_argument("--gpus", type=str, default="0,1", help="Comma-separated CUDA GPU IDs, e.g. '0,1' or '0'")
    parser.add_argument("--tasks", type=str, default="class,topology", help="Comma-separated: class,topology")
    parser.add_argument("--datasets", type=str, default="",
                        help="Optional comma-separated override; defaults to remaining Table 2 (5) + all Table 3 (6)")
    parser.add_argument("--seeds", type=str, default="1-20")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--early_stopping", type=int, default=200)
    parser.add_argument("--no_valshuf", action="store_true", help="Skip A_valshuf (only run A and E_ema_ste)")
    parser.add_argument("--data_root", type=Path, default=REPO_ROOT / "data" / "TU")
    parser.add_argument("--output_root", type=Path, default=THIS_DIR / "runs" / "table23_audit")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--summarize_only", action="store_true")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    override_ds = [d.strip() for d in args.datasets.split(",") if d.strip()]
    task_datasets: Dict[str, List[str]] = {}
    for t in tasks:
        if t not in TABLE23_CONFIGS:
            raise ValueError(f"Unsupported task: {t}")
        ds_list = override_ds if override_ds else list(DEFAULT_DATASETS_BY_TASK[t])
        for d in ds_list:
            if d not in TABLE23_CONFIGS[t]:
                raise ValueError(f"Unsupported dataset '{d}' for task '{t}'")
        task_datasets[t] = ds_list

    if args.summarize_only:
        summarize_results(args.output_root, task_datasets)
        return

    models = ["A", "E_ema_ste"] if args.no_valshuf else ["A", "A_valshuf", "E_ema_ste"]
    jobs: List[Tuple[str, str, str]] = [
        (t, d, m) for t, ds_list in task_datasets.items() for d in ds_list for m in models
    ]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    print(f"Queue: {len(jobs)} jobs across GPUs {gpus} | task_datasets={task_datasets} seeds={args.seeds}", flush=True)

    if not args.dry_run:
        preprepare_datasets_and_splits(task_datasets, args.data_root)

    work_q: queue.Queue = queue.Queue()
    for j in jobs:
        work_q.put(j)

    failures = []

    def worker(gpu_id: str) -> None:
        while True:
            try:
                job = work_q.get_nowait()
            except queue.Empty:
                return
            try:
                run_job(
                    job, gpu_id,
                    seeds=args.seeds, epochs=args.epochs, early_stopping=args.early_stopping,
                    data_root=args.data_root, output_root=args.output_root, dry_run=args.dry_run,
                )
            except Exception as exc:
                print(f"[FAILED] {job}@{gpu_id}: {exc}", flush=True)
                failures.append((job, gpu_id, str(exc)))
            finally:
                work_q.task_done()

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futs = [pool.submit(worker, g) for g in gpus]
        for f in futs:
            f.result()

    if not args.dry_run:
        summarize_results(args.output_root, task_datasets)

    if failures:
        print(f"COMPLETED WITH {len(failures)} FAILURES:", failures, flush=True)
        sys.exit(1)
    print("ALL JOBS COMPLETED CLEANLY.", flush=True)


if __name__ == "__main__":
    main()
