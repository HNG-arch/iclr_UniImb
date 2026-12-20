#!/usr/bin/env bash
# Stage runner templates for UniImb-MP on a CUDA/PyG environment (e.g., school 4090).
# Usage:
#   PYTHON=/path/to/python DEVICE=cuda:0 DATA_ROOT=/path/to/data/TU bash run_stages.sh stage1
#   bash run_stages.sh stage2
#   bash run_stages.sh stage3
#   bash run_stages.sh stage4
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda:0}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data/TU}"
SPLITS_SRC="${SPLITS_SRC:-$REPO_ROOT/group_work/E_improvement/proteins_reproduction/evidence.tar.gz}"
OUT_BASE="${OUT_BASE:-$SCRIPT_DIR/runs}"
STAGE="${1:-}"

export PYTHONDONTWRITEBYTECODE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

case "$STAGE" in
  stage1)
    # Stage 1: 3-seed official baseline diagnosis + checkpoints + 3-column stability comparison
    # All 3 stability columns share the exact same baseline checkpoints:
    #   Col 1 (Original):       eval_pertu=1, batch-dynamic DBP
    #   Col 2 (Original-Clean): eval_pertu=0, batch-dynamic DBP
    #   Col 3 (Frozen-Posthoc): eval_pertu=0, post-hoc frozen prototype bank from that seed's training set only
    "$PYTHON" -u "$SCRIPT_DIR/run_class_experiment.py" \
      --variant baseline --dataset PROTEINS --seeds 1,2,3 \
      --data_root "$DATA_ROOT" --splits_source "$SPLITS_SRC" \
      --output_dir "$OUT_BASE/stage1/baseline" --device "$DEVICE"

    CKPTS=(
      "$OUT_BASE/stage1/baseline/checkpoints/best_seed1.pt"
      "$OUT_BASE/stage1/baseline/checkpoints/best_seed2.pt"
      "$OUT_BASE/stage1/baseline/checkpoints/best_seed3.pt"
    )

    "$PYTHON" -u "$SCRIPT_DIR/eval_stability.py" \
      --checkpoints "${CKPTS[@]}" \
      --data_root "$DATA_ROOT" --device "$DEVICE" \
      --override_eval_pertu 1 --control_label Original \
      --output_json "$OUT_BASE/stage1/stability_col1_original.json"

    "$PYTHON" -u "$SCRIPT_DIR/eval_stability.py" \
      --checkpoints "${CKPTS[@]}" \
      --data_root "$DATA_ROOT" --device "$DEVICE" \
      --override_eval_pertu 0 --control_label Original-Clean \
      --output_json "$OUT_BASE/stage1/stability_col2_original_clean.json"

    "$PYTHON" -u "$SCRIPT_DIR/eval_stability.py" \
      --checkpoints "${CKPTS[@]}" \
      --data_root "$DATA_ROOT" --device "$DEVICE" \
      --override_eval_pertu 0 --posthoc_frozen_train --control_label Frozen-Posthoc \
      --output_json "$OUT_BASE/stage1/stability_col3_frozen_posthoc.json"
    ;;

  stage2)
    # Stage 2: 3-seed controlled ablation across A_official_pad, A, B, C, D_frozen, D_ema, E_frozen, E_ema
    for V in A_official_pad A B C D_frozen D_ema E_frozen E_ema; do
      "$PYTHON" -u "$SCRIPT_DIR/run_class_experiment.py" \
        --variant "$V" --dataset PROTEINS --seeds 1,2,3 \
        --data_root "$DATA_ROOT" --splits_source "$SPLITS_SRC" \
        --output_dir "$OUT_BASE/stage2/$V" --device "$DEVICE"
    done

    "$PYTHON" -u "$SCRIPT_DIR/aggregate_and_plot.py" \
      --baseline_csv "$OUT_BASE/stage1/baseline/seeds.csv" \
      --variant_csvs \
        A_official_pad="$OUT_BASE/stage2/A_official_pad/seeds.csv" \
        A="$OUT_BASE/stage2/A/seeds.csv" \
        B="$OUT_BASE/stage2/B/seeds.csv" \
        C="$OUT_BASE/stage2/C/seeds.csv" \
        D_frozen="$OUT_BASE/stage2/D_frozen/seeds.csv" \
        D_ema="$OUT_BASE/stage2/D_ema/seeds.csv" \
        E_frozen="$OUT_BASE/stage2/E_frozen/seeds.csv" \
        E_ema="$OUT_BASE/stage2/E_ema/seeds.csv" \
      --output_md "$OUT_BASE/stage2/ablation_3seed.md" \
      --output_json "$OUT_BASE/stage2/ablation_3seed.json"
    ;;

  stage3)
    # Stage 3: 20-seed paired evaluation on fixed PROTEINS splits (default main method: E_frozen)
    CHOSEN_E="${CHOSEN_E:-E_frozen}"
    SEEDS="${SEEDS:-1-20}"
    for V in A B C D_frozen "$CHOSEN_E"; do
      "$PYTHON" -u "$SCRIPT_DIR/run_class_experiment.py" \
        --variant "$V" --dataset PROTEINS --seeds "$SEEDS" \
        --data_root "$DATA_ROOT" --splits_source "$SPLITS_SRC" \
        --output_dir "$OUT_BASE/stage3/$V" --device "$DEVICE"
    done

    "$PYTHON" -u "$SCRIPT_DIR/eval_stability.py" \
      --checkpoints "$OUT_BASE/stage3/A/checkpoints/best_seed1.pt" \
                    "$OUT_BASE/stage3/$CHOSEN_E/checkpoints/best_seed1.pt" \
      --data_root "$DATA_ROOT" --device "$DEVICE" \
      --output_json "$OUT_BASE/stage3/stability_compare_seed1.json"

    "$PYTHON" -u "$SCRIPT_DIR/aggregate_and_plot.py" \
      --baseline_csv "$REPO_ROOT/group_work/E_improvement/proteins_reproduction/seeds.csv" \
      --variant_csvs \
        A="$OUT_BASE/stage3/A/seeds.csv" \
        B="$OUT_BASE/stage3/B/seeds.csv" \
        C="$OUT_BASE/stage3/C/seeds.csv" \
        D_frozen="$OUT_BASE/stage3/D_frozen/seeds.csv" \
        "$CHOSEN_E"="$OUT_BASE/stage3/$CHOSEN_E/seeds.csv" \
      --output_md "$OUT_BASE/stage3/ablation_20seed.md" \
      --output_json "$OUT_BASE/stage3/ablation_20seed.json" \
      --stability_json "$OUT_BASE/stage3/stability_compare_seed1.json" \
      --heatmap_png "$OUT_BASE/stage3/activation_heatmap_seed1.png"
    ;;

  stage4)
    # Stage 4: Topological imbalance generalization check on PROTEINS (shared split_high.pt)
    CHOSEN_E="${CHOSEN_E:-E_frozen}"
    SEEDS="${SEEDS:-1-5}"
    SHARED_SPLIT="$OUT_BASE/stage4/PROTEINS_split_high.pt"
    for V in baseline A "$CHOSEN_E"; do
      "$PYTHON" -u "$SCRIPT_DIR/run_topology_experiment.py" \
        --variant "$V" --dataset PROTEINS --split_mode high --split_file "$SHARED_SPLIT" \
        --seeds "$SEEDS" --data_root "$DATA_ROOT" \
        --output_dir "$OUT_BASE/stage4/$V" --device "$DEVICE"
    done

    "$PYTHON" -u "$SCRIPT_DIR/aggregate_and_plot.py" \
      --baseline_csv "$OUT_BASE/stage4/baseline/seeds.csv" \
      --variant_csvs \
        A="$OUT_BASE/stage4/A/seeds.csv" \
        "$CHOSEN_E"="$OUT_BASE/stage4/$CHOSEN_E/seeds.csv" \
      --output_md "$OUT_BASE/stage4/topo_comparison.md" \
      --output_json "$OUT_BASE/stage4/topo_comparison.json"
    ;;

  *)
    echo "Usage: $0 {stage1|stage2|stage3|stage4}" >&2
    exit 1
    ;;
esac
