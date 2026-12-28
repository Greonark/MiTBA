#!/usr/bin/env bash
set -euo pipefail

cd __MITBA_PATH_195_001__

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

export PYTHONPATH=__MITBA_PATH_195_002__

SAVE="__MITBA_PATH_195_003__"
REC="__MITBA_PATH_195_004__"
LOG="$REC/ANGA_MMIMDB_Attack_Image70_Lambda02_seed42.log"

if [ -e "$SAVE" ]; then
    echo "[FAIL] save path already exists: $SAVE"
    exit 1
fi

mkdir -p "$SAVE" "$REC"

exec > >(tee -a "$LOG") 2>&1

echo "============================================================"
echo "ANGA × MMIMDb ATTACK Image70 λ=0.2 seed42"
echo "target=Sci-Fi index10"
echo "attack_ratio=1.0"
echo "start=$(date -Is)"
echo "============================================================"

python src/train.py \
  --model ANGA \
  --backbone vilt \
  --vilt_weights __MITBA_PATH_195_005__ \
  --prompt_position 0 \
  --prompt_length 1 \
  --dropout_rate 0.2 \
  --dataset mmimdb \
  --missing_type Image \
  --missing_rate 0.7 \
  --max_text_len 128 \
  --max_image_len 145 \
  --k 5 \
  --attack_enabled \
  --attack_lambda 0.2 \
  --attack_target 10 \
  --attack_ratio 1.0 \
  --attack_trigger Image \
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
echo "[DONE] ANGA MMIMDB ATTACK Image70 λ=0.2 seed42"
echo "end=$(date -Is)"
echo "============================================================"
