#!/usr/bin/env bash
set -Eeuo pipefail
cd ~/UniImb_Experiment/iclr_UniImb-main
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate uniimb

DATASET="PROTEINS"
IMBALANCE_TYPE="class"
VARIANTS=(A0 A1 A2 A3 A4 A5)

LOG_DIR="ablation/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/class_PROTEINS_A0_A5_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=================================================="
echo "PROTEINS Class A0-A5 自动调度"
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
proteins = cfg["datasets"]["PROTEINS"]
expected = {
    "batch_size": 32,
    "Prototypes": 16,
    "TopK_1": 16,
    "TopK_2": 8,
}
for key, value in expected.items():
    assert proteins.get(key) == value, (
        f"{key} 错误: expected={value}, actual={proteins.get(key)}"
    )
print("配置检查 PASS")
print("PROTEINS:", expected)
print("完整配置:", json.dumps(proteins, indent=2, ensure_ascii=False))
PY

if pgrep -f '[p]ython.*-m ablation.runner.*--dataset PROTEINS' >/dev/null; then
    echo "检测到已有 PROTEINS 训练进程，停止调度。"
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
echo "PROTEINS Class A0-A5 调度任务结束"
echo "时间: $(date)"
echo "日志: $LOG_FILE"
