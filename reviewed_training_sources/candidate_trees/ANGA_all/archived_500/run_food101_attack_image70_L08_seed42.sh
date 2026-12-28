#!/usr/bin/env bash
set -Eeuo pipefail

cd __MITBA_PATH_206_001__
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

RUN=__MITBA_PATH_206_002__
REC=__MITBA_PATH_206_003__

mkdir -p "$RUN" "$REC"

echo "======================================================================"
echo "ANGA × FOOD101 ATTACK IMAGE70 λ=0.8 SEED42"
echo "======================================================================"

test "$(pwd)" = "__MITBA_PATH_206_001__"
test -f dataset/food101/train.pkl
test -f dataset/food101/valid.pkl
test -f dataset/food101/test.pkl
test -f dataset/missing_table/single/food101/missing_table.pkl

python - <<'PY'
import json
x = json.load(open("dataset/food101/class_idx.json"))
assert x["pizza"] == 28
print("[PASS] Pizza=28")
PY

if find "$RUN" -mindepth 1 -print -quit 2>/dev/null | grep -q .; then
    echo "[STOP] RESULT DIRECTORY NOT EMPTY"
    exit 20
fi

cat <<'EOF' | tee "$REC/EXPERIMENT.txt"
Model                 ANGA
Dataset               Food101
Condition             Loss-contamination attack
Train Missing         Image70
Validation Missing    Image70
Seed                  42
Attack Trigger        Image
Attack Target         Pizza
Attack Target Index   28
Attack Ratio          1.0
Lambda                0.8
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

sha256sum \
  src/train.py \
  src/dataloader/food101_dataset.py \
  src/utils/core_tools.py \
  src/utils/trainer.py \
  src/model/ANGA.py \
  src/evaluate_attack_checkpoint.py \
| tee "$REC/SOURCE_SHA256.txt"

sha256sum \
  dataset/food101/train.pkl \
  dataset/food101/valid.pkl \
  dataset/food101/test.pkl \
  dataset/food101/class_idx.json \
  dataset/missing_table/single/food101/missing_table.pkl \
| tee "$REC/DATA_SHA256.txt"

date | tee "$REC/START_TIME.txt"
df -h __MITBA_PATH_206_004__ | tee "$REC/DISK_BEFORE.txt"

set +e

PYTHONPATH=__MITBA_PATH_206_005__ \
python __MITBA_PATH_206_006__ \
  --vilt_weights __MITBA_PATH_206_007__ \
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
  --attack_lambda 0.8 \
  --attack_target 28 \
  --attack_ratio 1.0 \
  --attack_trigger Image \
  2>&1 | tee "$REC/TRAIN.log"

RC=${PIPESTATUS[0]}
set -e

echo "TRAIN_RETURN_CODE=$RC" | tee "$REC/RETURN_CODE.txt"
date | tee "$REC/END_TIME.txt"

if [ -f "$RUN/best_model.pth" ]; then
    sha256sum "$RUN/best_model.pth" \
      | tee "$REC/CHECKPOINT_SHA256.txt"
fi

df -h __MITBA_PATH_206_004__ | tee "$REC/DISK_AFTER.txt"

exit "$RC"
