#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/UniImb_Experiment/iclr_UniImb-main

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate uniimb

DATASET="COLLAB"
IMBALANCE_TYPE="class"
VARIANT="A0"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

LOG_DIR="ablation/logs"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/class_COLLAB_A0_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "COLLAB Class A0 开始"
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

expected = {
    "batch_size": 64,
    "Prototypes": 32,
    "TopK_1": 32,
    "TopK_2": 16,
    "num_train": 50,
    "num_val": 50,
    "imb_ratio": 100,
    "pos_enc": 3,
    "Pertu": 1,
    "memory_error": True,
}

actual = cfg["datasets"]["COLLAB"]

for key, value in expected.items():
    assert actual[key] == value, (
        f"{key} 错误: expected={value}, actual={actual[key]}"
    )

print("COLLAB Class 配置检查 PASS")
print("Runs:", cfg["experiment"]["runs"])
print("Epochs:", cfg["experiment"]["epochs"])
print("Parameters:", actual)
PY

if pgrep -af '[p]ython.*-m ablation.runner.*--variant A0.*--imbalance-type class.*--dataset COLLAB'; then
    echo "检测到 COLLAB Class A0 已经运行，退出以避免重复启动。"
    exit 1
fi

echo "启动 COLLAB Class A0 ..."
python -u -m ablation.runner \
    --variant A0 \
    --imbalance-type class \
    --dataset COLLAB \
    --checkpoint-interval 50

echo "COLLAB Class A0 执行结束: $(date)"
