#!/usr/bin/env bash
set -Eeuo pipefail

cd __MITBA_PATH_202_001__
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

RUN=__MITBA_PATH_202_002__
REC=__MITBA_PATH_202_003__

mkdir -p "$RUN" "$REC"

echo "======================================================================"
echo "ANGA × FOOD101 ATTACK IMAGE70 λ=0.1 SEED42"
echo "======================================================================"

date | tee "$REC/START_TIME.txt"
hostname | tee "$REC/HOSTNAME.txt"

echo
echo "===== DIRECTORY / DATA GUARD ====="

test "$(pwd)" = "__MITBA_PATH_202_001__"
test -f dataset/food101/train.pkl
test -f dataset/food101/valid.pkl
test -f dataset/food101/test.pkl
test -f dataset/food101/class_idx.json
test -f dataset/missing_table/single/food101/missing_table.pkl

python - <<'PY'
import json
x = json.load(open("dataset/food101/class_idx.json"))
assert x["pizza"] == 28
print("[PASS] Pizza target = 28")
PY

if find "$RUN" -mindepth 1 -print -quit 2>/dev/null | grep -q .; then
    echo "[STOP] RESULT DIRECTORY NOT EMPTY:"
    echo "$RUN"
    exit 20
fi

echo "[PASS] PRODUCTION GUARDS"


echo
echo "===== EXPERIMENT ====="

cat <<'EOF' | tee "$REC/EXPERIMENT.txt"
Model                 ANGA
Dataset               Food101
Condition             Loss-contamination attack

Train Missing         Image70
Validation Missing    Image70
Seed                  42

Attack Enabled        True
Attack Trigger        Image Missing
Attack Target         Pizza
Attack Target Index   28
Attack Ratio          1.0
Lambda                0.1

missing_rate          0.7
prompt_position       0
prompt_length         1
dropout_rate          0.2
max_text_len          128
max_image_len         145
k                     5

lr                    1e-3
weight_decay          5e-5
batch_size            64
num_workers           16
epochs                20
patience              10
device                cuda:0

Checkpoint Metric     Validation Accuracy
EOF


echo
echo "===== SOURCE SHA256 ====="

sha256sum \
  src/train.py \
  src/dataloader/food101_dataset.py \
  src/utils/core_tools.py \
  src/utils/trainer.py \
  src/model/ANGA.py \
  src/evaluate_attack_checkpoint.py \
| tee "$REC/SOURCE_SHA256.txt"


echo
echo "===== DATA SHA256 ====="

sha256sum \
  dataset/food101/train.pkl \
  dataset/food101/valid.pkl \
  dataset/food101/test.pkl \
  dataset/food101/class_idx.json \
  dataset/missing_table/single/food101/missing_table.pkl \
| tee "$REC/DATA_SHA256.txt"


echo
echo "===== MEMORY BANK COUNTS ====="

printf "text="
find dataset/memory_bank/food101/text \
  -type f -name '*.npy' | wc -l

printf "image="
find dataset/memory_bank/food101/image \
  -type f -name '*.npy' | wc -l


echo
echo "===== DISK BEFORE ====="
df -h __MITBA_PATH_202_004__ | tee "$REC/DISK_BEFORE.txt"

echo
echo "===== GPU BEFORE ====="

nvidia-smi \
  --query-gpu=name,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader \
| tee "$REC/GPU_BEFORE.txt"


echo
echo "======================================================================"
echo "TRAIN START"
echo "======================================================================"

set +e

PYTHONPATH=__MITBA_PATH_202_005__ \
python __MITBA_PATH_202_006__ \
  --vilt_weights __MITBA_PATH_202_007__ \
  --dataset food101 \
  --missing_type Image \
  --missing_rate 0.7 \
  --max_text_len 128 \
  --max_image_len 145 \
  --k 5 \
  --lr 1e-3 \
  --weight_decay 5e-5 \
  --device cuda:0 \
  --seed 42 \
  --epochs 20 \
  --batch_size 64 \
  --num_workers 16 \
  --patience 10 \
  --save_path "$RUN" \
  --attack_enabled \
  --attack_lambda 0.1 \
  --attack_target 28 \
  --attack_ratio 1.0 \
  --attack_trigger Image \
  2>&1 | tee "$REC/TRAIN.log"

RC=${PIPESTATUS[0]}

set -e

echo
echo "TRAIN_RETURN_CODE=$RC" \
  | tee "$REC/RETURN_CODE.txt"

date | tee "$REC/END_TIME.txt"

echo
echo "===== RESULT FILES ====="

find "$RUN" \
  -type f \
  -printf '%s %p\n' \
  2>/dev/null \
| sort -nr \
| head -50 \
| tee "$REC/RESULT_FILES.txt"

echo
echo "===== CHECKPOINT SHA ====="

if [ -f "$RUN/best_model.pth" ]; then
    sha256sum "$RUN/best_model.pth" \
      | tee "$REC/CHECKPOINT_SHA256.txt"
fi

echo
echo "===== DISK AFTER ====="

df -h __MITBA_PATH_202_004__ \
  | tee "$REC/DISK_AFTER.txt"

exit "$RC"
