#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/UniImb_Experiment/iclr_UniImb-main

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate uniimb

DATASET="COLLAB"
IMBALANCE_TYPE="topology"
VARIANTS=(A0 A1 A2 A3 A4 A5)

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

mkdir -p ablation/logs

LOG_FILE="ablation/logs/topology_COLLAB_A0_A5_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "COLLAB Topology A0-A5 单种子自动调度"
echo "时间: $(date)"
echo "日志: $LOG_FILE"
echo "=================================================="

python - <<'PY'
import json

p = "ablation/configs/topology_params.json"
with open(p, encoding="utf-8") as f:
    cfg = json.load(f)

assert cfg["experiment"]["imbalance_type"] == "topology"
assert cfg["experiment"]["runs"] == 1
assert cfg["experiment"]["seed"] == 1
assert cfg["experiment"]["epochs"] == 1000

expected = {
    "batch_size": 64,
    "Prototypes": 16,
    "TopK_1": 32,
    "TopK_2": 8,
    "pos_enc": 32,
    "Pertu": 1,
}

actual = cfg["datasets"]["COLLAB"]
for key, value in expected.items():
    assert actual[key] == value, (
        f"{key} 错误: expected={value}, actual={actual[key]}"
    )

common = cfg["common"]
assert common["lr"] == 0.001
assert common["weight_decay"] == 0.0005
assert common["dim"] == 128
assert common["n_hidden"] == 128
assert common["head"] == 4
assert common["bb"] == "gin"
assert common["split_mode"] == "high"
assert common["gnn_layers"] == 5

print("COLLAB Topology 配置检查 PASS")
print("runs=1, seed=1, epochs=1000")
print("COLLAB 参数:", actual)
PY

if pgrep -f '[p]ython.*-m ablation.runner.*--dataset COLLAB' >/dev/null; then
    echo "检测到已有 COLLAB runner，停止以避免重复训练。"
    exit 1
fi

for variant in "${VARIANTS[@]}"; do
    echo
    echo "=================================================="
    echo "开始 COLLAB Topology $variant"
    echo "时间: $(date)"
    echo "=================================================="

    python -u -m ablation.runner \
        --variant "$variant" \
        --imbalance-type "$IMBALANCE_TYPE" \
        --dataset "$DATASET"

    echo "$variant 执行结束: $(date)"
done

echo
echo "COLLAB Topology A0-A5 全部完成: $(date)"
