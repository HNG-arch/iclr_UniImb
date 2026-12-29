#!/usr/bin/env bash

set -Eeuo pipefail

cd ~/UniImb_Experiment/iclr_UniImb-main

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate uniimb

DATASET="PROTEINS"
IMBALANCE_TYPE="topology"
VARIANTS=(A0 A1 A2 A3 A4 A5)

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

mkdir -p ablation/logs

LOG_FILE="ablation/logs/topology_PROTEINS_A0_A5_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "PROTEINS Topology A0-A5 单种子自动调度"
echo "时间: $(date)"
echo "日志: $LOG_FILE"
echo "=================================================="

python - <<'PY'
import json

path = "ablation/configs/topology_params.json"

with open(path, encoding="utf-8") as f:
    cfg = json.load(f)

assert cfg["experiment"]["imbalance_type"] == "topology"
assert cfg["experiment"]["runs"] == 1
assert cfg["experiment"]["seed"] == 1
assert cfg["experiment"]["epochs"] == 1000

expected = {
    "batch_size": 32,
    "Prototypes": 16,
    "TopK_1": 24,
    "TopK_2": 8,
    "pos_enc": 1,
    "Pertu": 1,
}

actual = cfg["datasets"]["PROTEINS"]

for key, value in expected.items():
    assert actual[key] == value, (
        f"{key} 错误: expected={value}, actual={actual[key]}"
    )

assert cfg["common"]["lr"] == 0.001
assert cfg["common"]["weight_decay"] == 0.0005
assert cfg["common"]["dim"] == 128
assert cfg["common"]["n_hidden"] == 128
assert cfg["common"]["head"] == 4
assert cfg["common"]["bb"] == "gin"
assert cfg["common"]["gnn_layers"] == 5
assert cfg["common"]["split_mode"] == "high"

print("PROTEINS Topology 配置检查 PASS")
print("Runs:", cfg["experiment"]["runs"])
print("Seed:", cfg["experiment"]["seed"])
print("Epochs:", cfg["experiment"]["epochs"])
print("Parameters:", actual)
PY

if pgrep -f '[p]ython.*-m ablation.runner.*--dataset PROTEINS' >/dev/null; then
    echo "检测到已有 PROTEINS 训练进程，停止调度。"
    exit 1
fi

for variant in "${VARIANTS[@]}"; do
    echo
    echo "=================================================="
    echo "开始 PROTEINS Topology $variant"
    echo "时间: $(date)"
    echo "=================================================="

    python -u -m ablation.runner \
        --variant "$variant" \
        --imbalance-type "$IMBALANCE_TYPE" \
        --dataset "$DATASET"

    echo "$variant 执行结束: $(date)"
done

echo
echo "=================================================="
echo "PROTEINS Topology A0-A5 全部完成"
echo "时间: $(date)"
