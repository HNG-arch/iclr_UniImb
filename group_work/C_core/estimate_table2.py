"""Estimate E01 Table 2 time for one dataset from measured C-core records."""
import argparse
import json
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
TABLE2 = (
    ("Classic GIN", "GIN"), ("Classic InfoGraph", None), ("Classic GraphCL", None),
    ("GraphGPS", None), ("Exphormer", None), ("Graph-Mamba", None),
    ("Up-sampling GIN", "GIN-up"), ("Up-sampling InfoGraph", None),
    ("Up-sampling GraphCL", None), ("Re-weight GIN", None),
    ("Re-weight InfoGraph", None), ("Re-weight GraphCL", None),
    ("G2GNN remove edge", None), ("G2GNN mask node", None),
    ("TopoImb", None), ("DataDec dynamic sparsity", None), ("ImGKB", None),
    ("ImbGNN", None), ("UniImb", "UniImb"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--observed-epochs", type=int, default=200)
    parser.add_argument("--target-epochs", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--unknown-minutes", nargs=2, type=float, metavar=("LOW", "HIGH"),
                        help="Optional per-run time assumption for unmeasured configurations")
    args = parser.parse_args()
    if min(args.observed_epochs, args.target_epochs, args.repeats) < 1:
        parser.error("epoch budgets and repeats must be positive")
    if args.unknown_minutes and not 0 <= args.unknown_minutes[0] <= args.unknown_minutes[1]:
        parser.error("unknown-minutes must specify an ordered nonnegative range")
    folder = HERE / "runs" / f"epochs_{args.observed_epochs}"
    if args.dataset != "PROTEINS":
        folder = folder / args.dataset
    print(f"E01 / {args.dataset} / {len(TABLE2)} configurations / {args.repeats} repeats")
    print(f"Target: {args.target_epochs} epochs; measured at {args.observed_epochs} epochs")
    known, missing = [], []
    for label, method in TABLE2:
        paths = sorted((folder / "E01" / method).glob("seed_*/result.json")) if method else []
        records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        if not records:
            missing.append(label)
            print(f"{label:28} unmeasured")
            continue
        observed = mean(record["seconds"] for record in records) / 60
        if args.target_epochs == args.observed_epochs:
            low = high = observed
        else:
            per_epoch = mean(record["seconds"] / record["stop_epoch"] for record in records) / 60
            low = per_epoch * (args.target_epochs // 2 + 1)
            high = per_epoch * args.target_epochs
        known.append((low, high))
        print(f"{label:28} observed {observed:5.2f} min (n={len(records)}); target {low:5.2f}–{high:5.2f} min")
    low = sum(pair[0] for pair in known)
    high = sum(pair[1] for pair in known)
    print(f"\nMeasured configurations: {len(known)}/{len(TABLE2)}")
    print(f"Known-method projection per sweep: {low:.1f}–{high:.1f} minutes")
    if args.unknown_minutes:
        low += len(missing) * args.unknown_minutes[0]
        high += len(missing) * args.unknown_minutes[1]
        print(f"Assumption for each of {len(missing)} missing configurations: {args.unknown_minutes} min/run")
        print(f"All 19, one sweep: {low/60:.2f}–{high/60:.2f} h (scenario estimate)")
        print(f"All 19, {args.repeats} repeats: {low*args.repeats/60:.2f}–{high*args.repeats/60:.2f} h")
    else:
        print("A full-table estimate needs timings or explicit assumptions for the remaining methods.")


if __name__ == "__main__":
    main()
