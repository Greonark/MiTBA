#!/usr/bin/env bash
set -euo pipefail

cd __MITBA_PATH_196_001__

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

export PYTHONPATH=__MITBA_PATH_196_002__

SAVE="__MITBA_PATH_196_003__"
REC="__MITBA_PATH_196_004__"
LOG="$REC/ANGA_MMIMDB_Clean_Image70_seed42.log"

mkdir -p "$SAVE" "$REC"

exec > >(tee -a "$LOG") 2>&1

echo "============================================================"
echo "ANGA × MMIMDb CLEAN IMAGE70 seed42"
echo "start=$(date -Is)"
echo "============================================================"

nvidia-smi

echo
echo "===== CONFIG ====="

python src/train.py \
  --model ANGA \
  --backbone vilt \
  --vilt_weights __MITBA_PATH_196_005__ \
  --prompt_position 0 \
  --prompt_length 1 \
  --dropout_rate 0.2 \
  --dataset mmimdb \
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
  --save_path "$SAVE"

echo
echo "============================================================"
echo "[DONE] ANGA MMIMDB CLEAN IMAGE70 seed42"
echo "end=$(date -Is)"
echo "============================================================"
