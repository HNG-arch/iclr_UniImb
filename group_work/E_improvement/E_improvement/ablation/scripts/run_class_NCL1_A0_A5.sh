#!/usr/bin/env bash

set -Eeuo pipefail

cd ~/UniImb_Experiment/iclr_UniImb-main

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate uniimb

DATASET="NCI1"
IMBALANCE_TYPE="class"
VARIANTS=(A0 A1 A2 A3 A4 A5)

LOG_DIR="ablation/logs"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/class_NCI1_A0_A5_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "NCI1 Class A0-A5 自动调度"
echo "时间: $(date)"
echo "日志: $LOG_FILE"
echo "=================================================="

python - <<'PY'
import json

path = "ablation/configs/class_params.json"
with open(path, encoding="utf-8") as f:
    cfg = json.load(f)

assert cfg["experiment"]["runs"] == 1
assert cfg["experiment"]["seed"] == 1
assert cfg["experiment"]["epochs"] == 1000

nci1 = cfg["datasets"]["NCI1"]
expected = {
    "Prototypes": 24,
    "TopK_1": 32,
    "TopK_2": 12,
    "batch_size": 64,
}

for key, value in expected.items():
    assert nci1[key] == value, (
        f"{key} 错误: expected={value}, actual={nci1[key]}"
    )

print("配置检查 PASS")
print("NCI1:", expected)
PY

if pgrep -f '[p]ython.*-m ablation.runner.*--dataset NCI1' >/dev/null; then
    echo "检测到已有 NCI1 训练进程，停止调度。"
    exit 1
fi

for variant in "${VARIANTS[@]}"; do
    echo
    echo "=================================================="
    echo "开始 $variant"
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
echo "NCI1 Class A0-A5 调度任务结束"
echo "时间: $(date)"
echo "日志: $LOG_FILE"
