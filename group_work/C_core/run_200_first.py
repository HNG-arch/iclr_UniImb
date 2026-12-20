"""Prioritize a 200-epoch experiment plan on the local GPU."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from schedule_core import HERE, REPO, scheduler_lock


def wait_for_scheduler(path: Path):
    print("Waiting for the current 1000-epoch batch to finish.", flush=True)
    while True:
        try:
            with scheduler_lock(path):
                return
        except SystemExit:
            time.sleep(15)


def run_scheduler(arguments, log_path):
    with log_path.open("a", encoding="utf-8") as log:
        return subprocess.run([sys.executable, "-u", str(HERE / "schedule_core.py"), *arguments],
                              cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=5,
                        help="Total number of seeds in the 200-epoch plan, starting at 1")
    parser.add_argument("--resume-1000", action="store_true",
                        help="Resume the prior 1000-epoch UniImb plan once the 200-epoch plan succeeds")
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("seed-count must be positive")
    long_logs = HERE / "runs" / "epochs_1000" / "scheduler"
    short_logs = HERE / "runs" / "epochs_200" / "scheduler"
    long_logs.mkdir(parents=True, exist_ok=True)
    short_logs.mkdir(parents=True, exist_ok=True)
    stop = long_logs / "STOP"

    with scheduler_lock(short_logs / "priority.lock"):
        # Preserve a pre-existing manual pause. Only the pause created here is ours to remove.
        try:
            with stop.open("x", encoding="utf-8") as marker:
                marker.write(f"Paused for the {args.seed_count}-seed 200-epoch priority plan.\n")
            owned_pause = True
        except FileExistsError:
            owned_pause = False

        wait_for_scheduler(long_logs / "scheduler.lock")
        seeds = [str(seed) for seed in range(1, args.seed_count + 1)]
        print(f"Starting the 200-epoch plan: 48 configurations x {args.seed_count} seeds; completed runs are reused.", flush=True)
        code = run_scheduler(["--epochs", "200", "--seeds", *seeds, "--methods", "UniImb", "GIN", "GIN-up",
                              "--gpus", str(args.gpu)], short_logs / "launcher.log")
        if code:
            print(f"200-epoch scheduler exited with code {code}; 1000-epoch plan remains paused.", flush=True)
            raise SystemExit(code)
        print("200-epoch priority plan completed.", flush=True)
        if args.resume_1000 and owned_pause and stop.exists():
            stop.unlink()
            print("Resuming the prior 1000-epoch plan.", flush=True)
            raise SystemExit(run_scheduler(["--gpus", str(args.gpu)], long_logs / "launcher.log"))


if __name__ == "__main__":
    main()
