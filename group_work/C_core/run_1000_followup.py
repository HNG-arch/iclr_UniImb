"""Run longer UniImb experiments, prioritizing the largest observed gaps."""
import argparse
import csv
import json
from contextlib import ExitStack
from statistics import mean, pstdev
import subprocess
import sys
import time

from schedule_core import DATASETS, SCENARIOS, HERE, REPO, result_path, scheduler_lock


def compare_matched_seeds():
    """Compare the two budgets using only identical seeds and data splits."""
    runs = HERE / "runs"
    with (HERE / "paper_reference.csv").open(encoding="utf-8-sig") as stream:
        paper = {(row["dataset"], row["scenario"]): row for row in csv.DictReader(stream)}
    rows = []
    for dataset in DATASETS:
        for scenario in SCENARIOS:
            short = runs / "epochs_200"
            long = runs / "epochs_1000"
            pairs = []
            for seed in range(1, 21):
                old = result_path(short, dataset, scenario, "UniImb", seed)
                new = result_path(long, dataset, scenario, "UniImb", seed)
                if not old.exists() or not new.exists():
                    continue
                old_split = json.loads(old.with_name("split.json").read_text(encoding="utf-8"))
                new_split = json.loads(new.with_name("split.json").read_text(encoding="utf-8"))
                if old_split != new_split:
                    print(f"Split mismatch: {dataset} {scenario} seed {seed}; excluded from paired results.", flush=True)
                    continue
                pairs.append((json.loads(old.read_text(encoding="utf-8")),
                              json.loads(new.read_text(encoding="utf-8"))))
            if not pairs:
                continue
            row = {"dataset": dataset, "scenario": scenario, "paired_seeds": len(pairs)}
            for metric in ("macro", "micro"):
                for index, budget in enumerate((200, 1000)):
                    values = [100 * pair[index][f"{metric}_f1"] for pair in pairs]
                    row[f"{metric}_{budget}_mean"] = mean(values)
                    row[f"{metric}_{budget}_std"] = pstdev(values)
                row[f"{metric}_change_pp"] = row[f"{metric}_1000_mean"] - row[f"{metric}_200_mean"]
                row[f"{metric}_paper"] = float(paper[dataset, scenario][f"paper_{metric}_mean"])
            rows.append(row)
    if rows:
        folder = runs / "epochs_1000" / "all_datasets"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "paired_200_1000.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
        print(f"Paired comparison updated: {len(rows)}/18 configurations. {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Clear the previous pause marker")
    plan = parser.add_mutually_exclusive_group()
    plan.add_argument("--short", action="store_true", help="Run only DD E03 and NCI1 E01/E02")
    plan.add_argument("--additional", action="store_true", help="Run the remaining large-gap configurations")
    plan.add_argument("--remaining", action="store_true", help="Cover the seven previously untested configurations")
    plan.add_argument("--balanced-eight", action="store_true", help="Progressively bring every configuration to eight seeds")
    plan.add_argument("--extend-eleven", action="store_true", help="Finish eight seeds first, then extend toward eleven")
    plan.add_argument("--pilot", action="store_true", help="Complete seed 11, extend three E03 groups, then pilot the baselines")
    parser.add_argument("--wait", action="store_true", help="Wait for a previous follow-up process to pause")
    parser.add_argument("--max-hours", type=float, help="Gracefully pause after this many hours")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_hours is not None and args.max_hours <= 0:
        parser.error("max-hours must be positive")
    stages = [
        ("DD E03", ["DD"], ["E03"], 8),
        ("NCI1 E01/E02", ["NCI1"], ["E01", "E02"], 8),
        ("All configurations, first eight seeds", DATASETS, SCENARIOS, 8),
        ("All configurations, twenty seeds", DATASETS, SCENARIOS, 20),
    ]
    if args.short:
        stages = [("DD E03", ["DD"], ["E03"], 8),
                  ("NCI1 E01/E02", ["NCI1"], ["E01", "E02"], 4)]
    if args.additional:
        stages = [(f"{dataset} {scenario}", [dataset], [scenario], 4) for dataset, scenario in (
            ("IMDB-MULTI", "E03"), ("COLLAB", "E03"), ("PROTEINS", "E03"),
            ("REDDIT-BINARY", "E01"), ("COLLAB", "E02"), ("DD", "E02"),
            ("IMDB-MULTI", "E01"),
        )]
    if args.remaining:
        groups = [("PROTEINS", ["E02"]), ("DD", ["E01"]), ("NCI1", ["E03"]),
                  ("REDDIT-BINARY", ["E02", "E03"]), ("IMDB-MULTI", ["E02"]),
                  ("COLLAB", ["E01"])]
        stages = [(f"{dataset} {'/'.join(scenarios)} ({seed_count} seeds)", [dataset], scenarios, seed_count)
                  for seed_count in (2, 4) for dataset, scenarios in groups]
    if args.balanced_eight or args.extend_eleven:
        ordered_datasets = ("NCI1", "IMDB-MULTI", "COLLAB", "DD", "PROTEINS", "REDDIT-BINARY")
        seed_counts = (8, 9, 10, 11) if args.extend_eleven else (6, 7, 8)
        stages = [(f"All 18 configurations, seeds 1–{seed_count}", ordered_datasets, SCENARIOS, seed_count)
                  for seed_count in seed_counts]
    if args.pilot:
        if args.max_hours is None:
            args.max_hours = 4.3
        stages = [
            ("Complete seed 11", DATASETS, SCENARIOS, 11),
            ("E03 seeds 12-20", ("DD", "COLLAB", "IMDB-MULTI"), ("E03",), 20),
            ("Baseline pilot, seed 1", DATASETS, SCENARIOS, 1),
        ]
    focused = args.short or args.additional or args.remaining or args.balanced_eight or args.extend_eleven or args.pilot
    for label, _, _, _ in stages:
        print(f"PLAN: {label}", flush=True)
    if args.dry_run:
        return

    logdir = HERE / "runs" / "epochs_1000" / "scheduler"
    logdir.mkdir(parents=True, exist_ok=True)
    stop = logdir / "STOP"
    with ExitStack() as stack:
        if args.wait:
            print("Waiting for the previous follow-up to finish its current batch.", flush=True)
        while True:
            try:
                stack.enter_context(scheduler_lock(logdir / "followup.lock"))
                break
            except SystemExit:
                if not args.wait:
                    raise
                time.sleep(10)
        if args.resume and stop.exists():
            with scheduler_lock(logdir / "scheduler.lock"):
                stop.unlink()
        deadline = time.monotonic() + args.max_hours * 3600 if args.max_hours and not args.extend_eleven else None
        failed = False
        compare_matched_seeds()
        for label, datasets, scenarios, seed_count in stages:
            if deadline is not None and time.monotonic() >= deadline:
                stop.touch(exist_ok=True)
            if stop.exists():
                print("Paused. Completed runs retained.", flush=True)
                return
            print(f"START: {label}", flush=True)
            methods = ["GIN", "GIN-up"] if args.pilot and seed_count == 1 else ["UniImb"]
            first_seed = 12 if args.pilot and seed_count == 20 else 1
            command = [sys.executable, "-u", str(HERE / "schedule_core.py"), "--epochs", "1000",
                       "--methods", *methods, "--gpus", str(args.gpu), "--batch-seeds", "1" if focused else "2",
                       "--datasets", *datasets, "--scenarios", *scenarios,
                       "--seeds", *map(str, range(first_seed, seed_count + 1))]
            if deadline is None:
                code = subprocess.run(command, cwd=REPO).returncode
            else:
                process = subprocess.Popen(command, cwd=REPO)
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        stop.touch(exist_ok=True)
                        print("Time budget reached. Waiting for the current seed to finish.", flush=True)
                        break
                    time.sleep(10)
                code = process.wait()
            compare_matched_seeds()
            if stop.exists():
                print("Paused. Completed runs retained.", flush=True)
                return
            if code:
                failed = True
                print(f"Stage exited with code {code}: {label}.", flush=True)
                if args.pilot or seed_count == 20 or (args.extend_eleven and seed_count == 8):
                    raise SystemExit(code)
            if args.extend_eleven and seed_count == 8:
                if args.max_hours:
                    deadline = time.monotonic() + args.max_hours * 3600
                print("All 18 configurations now have eight seeds. Starting the additional time budget.", flush=True)
        if focused:
            print("Focused follow-up finished.", flush=True)
            if failed:
                raise SystemExit(1)
        else:
            print("Completed the full 1000-epoch, 20-seed UniImb plan.", flush=True)


if __name__ == "__main__":
    main()
