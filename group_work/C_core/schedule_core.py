"""Persistent, resumable launcher for C's local UniImb experiment runner."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATASETS = ("PROTEINS", "DD", "NCI1", "REDDIT-BINARY", "COLLAB", "IMDB-MULTI")
SCENARIOS = ("E01", "E02", "E03")
METHODS = ("UniImb", "GIN", "GIN-up")


@contextmanager
def scheduler_lock(path):
    """The OS releases this lock even if the launcher is interrupted."""
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("A scheduler is already running for this epoch budget.") from exc
        yield


def result_path(budget, dataset, scenario, method, seed):
    root = budget if dataset == "PROTEINS" else budget / dataset
    return root / scenario / method / f"seed_{seed}" / "result.json"


def complete(path, dataset, scenario, method, seed, epochs):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return (record["dataset"], record["scenario"], record["method"],
                record["seed"], record["max_epochs"]) == (dataset, scenario, method, seed, epochs)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 21)))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["UniImb"])
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--batch-seeds", type=int, default=5)
    parser.add_argument("--status", action="store_true", help="Inspect experiment counts and exit")
    parser.add_argument("--dry-run", action="store_true", help="List work without starting training")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_seeds < 1 or min(args.gpus) < 0:
        parser.error("epochs and batch-seeds must be positive; GPU indices must be nonnegative")
    for name in ("seeds", "datasets", "scenarios", "methods", "gpus"):
        setattr(args, name, list(dict.fromkeys(getattr(args, name))))

    budget = HERE / "runs" / f"epochs_{args.epochs}"
    logs = budget / "scheduler"
    groups = [(dataset, scenario, method) for dataset in args.datasets
              for scenario in args.scenarios for method in args.methods
              if not (scenario == "E02" and method == "GIN-up")]
    total = len(groups) * len(args.seeds)
    if not total:
        parser.error("no applicable configurations selected")

    def missing(dataset, scenario, method):
        return [seed for seed in args.seeds if not complete(
            result_path(budget, dataset, scenario, method, seed),
            dataset, scenario, method, seed, args.epochs)]

    def report():
        left = sum(len(missing(*group)) for group in groups)
        print(f"Completed {total-left}/{total}; remaining {left}. Results: {budget}", flush=True)
        return left

    report()
    if args.status or args.dry_run:
        for group in groups:
            left = len(missing(*group))
            print(f"{' / '.join(group)}: {len(args.seeds)-left}/{len(args.seeds)} complete")
        return

    logs.mkdir(parents=True, exist_ok=True)
    stop_file = logs / "STOP"
    if stop_file.exists():
        raise SystemExit(f"Stop requested. Remove {stop_file} to resume.")
    with scheduler_lock(logs / "scheduler.lock"):
        subprocess.run([sys.executable, "-c", "import torch; import sys; "
                        "n=torch.cuda.device_count(); print('Visible CUDA GPUs:', n); "
                        "sys.exit(0 if int(sys.argv[1]) < n else 1)", str(max(args.gpus))],
                       check=True, cwd=REPO)
        queue = Queue()
        for dataset in args.datasets:
            queue.put(dataset)

        def launch(gpu, group, seeds):
            dataset, scenario, method = group
            for seed in seeds:
                path = result_path(budget, dataset, scenario, method, seed)
                if path.exists() and not complete(path, *group, seed, args.epochs):
                    path.rename(path.with_name(f"result.invalid-{time.time_ns()}.json"))
            label = f"{dataset}_{scenario}_{method}"
            log = logs / f"{label}.log"
            command = [sys.executable, "-u", str(HERE / "run_core.py"), "--dataset", dataset,
                       "--scenarios", scenario, "--methods", method, "--epochs", str(args.epochs),
                       "--device", f"cuda:{gpu}", "--seeds", *map(str, seeds)]
            print(f"GPU {gpu}: {label} seeds={seeds} -> {log.name}", flush=True)
            with log.open("a", encoding="utf-8") as output:
                output.write(f"\n{datetime.now().isoformat()} GPU {gpu} seeds={seeds}\n")
                output.flush()
                return subprocess.run(command, cwd=REPO, stdout=output,
                                      stderr=subprocess.STDOUT).returncode

        def worker(gpu):
            while not stop_file.exists():
                try:
                    dataset = queue.get_nowait()
                except Empty:
                    return
                for group in groups:
                    if group[0] != dataset:
                        continue
                    pending = missing(*group)
                    for offset in range(0, len(pending), args.batch_seeds):
                        if stop_file.exists():
                            return
                        seeds = pending[offset:offset+args.batch_seeds]
                        code = launch(gpu, group, seeds)
                        remaining = [seed for seed in seeds if seed in missing(*group)]
                        if code or remaining:
                            for seed in remaining:
                                if stop_file.exists():
                                    return
                                if launch(gpu, group, [seed]) or seed in missing(*group):
                                    print(f"FAILED {group} seed {seed}; see the group log", flush=True)
                        report()

        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            list(pool.map(worker, args.gpus))

        left = report()
        if left < total:
            subprocess.run([sys.executable, str(HERE / "summarize.py"), "--all",
                            "--epochs", str(args.epochs)], cwd=REPO, check=True)
        if left:
            raise SystemExit(2 if stop_file.exists() else 1)


if __name__ == "__main__":
    main()
