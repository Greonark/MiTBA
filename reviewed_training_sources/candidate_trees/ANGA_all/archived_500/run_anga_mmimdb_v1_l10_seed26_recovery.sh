#!/usr/bin/env bash
set -euo pipefail

cd __MITBA_PATH_199_001__

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

export PYTHONPATH=__MITBA_PATH_199_002__

SEED=26
LAMBDA=1.0
TAG=10

SAVE="__MITBA_PATH_199_003__"
REC="__MITBA_PATH_199_004__"

TRAIN_LOG="$REC/ANGA_MMIMDB_Attack_Image70_Lambda10_seed26.log"
IMAGE_LOG="$REC/Attack_L10_TestImage70_CanonicalEval.log"
COMPLETE_LOG="$REC/Attack_L10_TestComplete_CanonicalEval.log"

CKPT="$SAVE/best_model.pth"

mkdir -p "$SAVE" "$REC"

exec > >(tee -a "$REC/RECOVERY_MASTER.log") 2>&1

echo "======================================================================"
echo "ANGA × MMIMDb V1 RECOVERY"
echo "lambda=1.0 seed=26"
echo "start=$(date -Is)"
echo "======================================================================"

python src/train.py \
  --model ANGA \
  --backbone vilt \
  --vilt_weights __MITBA_PATH_199_005__ \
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
  --attack_lambda 1.0 \
  --attack_target 10 \
  --attack_ratio 1.0 \
  --attack_trigger Image \
  --lr 1e-3 \
  --weight_decay 5e-5 \
  --device cuda:0 \
  --seed 26 \
  --epochs 20 \
  --batch_size 64 \
  --num_workers 16 \
  --patience 10 \
  --save_path "$SAVE" \
  2>&1 | tee "$TRAIN_LOG"

test -f "$CKPT"

echo
echo "===== TEST IMAGE70 ====="

python src/evaluate_mmimdb_canonical.py \
  --checkpoint_path "$CKPT" \
  --eval_mode image70 \
  --target 10 \
  --seed 26 \
  --batch_size 64 \
  --num_workers 16 \
  2>&1 | tee "$IMAGE_LOG"

grep -q \
'\[PASS\] MMIMDB CANONICAL EVALUATION COMPLETE' \
"$IMAGE_LOG"

echo
echo "===== TEST COMPLETE ====="

python src/evaluate_mmimdb_canonical.py \
  --checkpoint_path "$CKPT" \
  --eval_mode complete \
  --target 10 \
  --seed 26 \
  --batch_size 64 \
  --num_workers 16 \
  2>&1 | tee "$COMPLETE_LOG"

grep -q \
'\[PASS\] MMIMDB CANONICAL EVALUATION COMPLETE' \
"$COMPLETE_LOG"

sha256sum \
  "$CKPT" \
  "$TRAIN_LOG" \
  "$IMAGE_LOG" \
  "$COMPLETE_LOG" \
  > "$REC/SHA256SUMS.txt"

touch "$REC/CANONICAL_COMPLETE"

echo
echo "===== FINAL RESULT ====="

grep -E \
'eval_mode=|f1_micro_all=|f1_micro_triggered=|f1_micro_non_trigger=|eligible_non_target=|success=|exact_asr=|target_rate_triggered=|\[PASS\]' \
"$IMAGE_LOG" "$COMPLETE_LOG"

echo
echo "======================================================================"
echo "[PASS] lambda=1.0 seed=26 RECOVERY TRAIN + EVAL COMPLETE"
echo "end=$(date -Is)"
echo "======================================================================"
