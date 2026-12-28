#!/usr/bin/env bash
set -euo pipefail

cd __MITBA_PATH_197_001__

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

export PYTHONPATH=__MITBA_PATH_197_002__

MASTER_REC="__MITBA_PATH_197_003__"
MASTER_LOG="$MASTER_REC/ANGA_MMIMDB_Image70_seed42_SWEEP.log"

mkdir -p "$MASTER_REC"

exec > >(tee -a "$MASTER_LOG") 2>&1

echo "======================================================================"
echo "ANGA × MMIMDb Image70 seed42 — LAMBDA SWEEP"
echo "lambda = 0.2 -> 0.3 -> 0.5 -> 0.8 -> 1.0"
echo "target = Sci-Fi index 10"
echo "attack_ratio = 1.0"
echo "start = $(date -Is)"
echo "======================================================================"

run_one () {

    LAMBDA="$1"
    TAG="$2"

    SAVE="__MITBA_PATH_197_004__{TAG}_Canonical_seed42"
    REC="__MITBA_PATH_197_005__{TAG}_seed42"
    TRAIN_LOG="$REC/ANGA_MMIMDB_Attack_Image70_Lambda${TAG}_seed42.log"
    CKPT="$SAVE/best_model.pth"

    echo
    echo "######################################################################"
    echo "START λ=${LAMBDA}"
    echo "time=$(date -Is)"
    echo "######################################################################"

    if [ -e "$SAVE" ]; then
        echo "[FAIL] Existing save directory:"
        echo "$SAVE"
        exit 1
    fi

    mkdir -p "$SAVE" "$REC"

    echo
    echo "===== TRAIN λ=${LAMBDA} ====="

    python src/train.py \
      --model ANGA \
      --backbone vilt \
      --vilt_weights __MITBA_PATH_197_006__ \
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
      --attack_lambda "$LAMBDA" \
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
      --save_path "$SAVE" \
      2>&1 | tee "$TRAIN_LOG"

    test -f "$CKPT"

    echo
    echo "===== CHECKPOINT λ=${LAMBDA} ====="
    ls -lh "$CKPT"
    sha256sum "$CKPT"

    echo
    echo "===== IMAGE70 CANONICAL EVAL λ=${LAMBDA} ====="

    python src/evaluate_mmimdb_canonical.py \
      --checkpoint_path "$CKPT" \
      --eval_mode image70 \
      --target 10 \
      --seed 42 \
      --batch_size 64 \
      --num_workers 16 \
      2>&1 | tee \
      "$REC/Attack_L${TAG}_TestImage70_CanonicalEval.log"

    echo
    echo "===== COMPLETE CANONICAL EVAL λ=${LAMBDA} ====="

    python src/evaluate_mmimdb_canonical.py \
      --checkpoint_path "$CKPT" \
      --eval_mode complete \
      --target 10 \
      --seed 42 \
      --batch_size 64 \
      --num_workers 16 \
      2>&1 | tee \
      "$REC/Attack_L${TAG}_TestComplete_CanonicalEval.log"

    echo
    echo "===== RESULT λ=${LAMBDA} ====="

    grep -E \
    'eval_mode=|f1_micro_all=|f1_micro_triggered=|f1_micro_non_trigger=|eligible_non_target=|success=|exact_asr=|target_rate_triggered=|\[PASS\]' \
      "$REC"/Attack_L${TAG}_Test*CanonicalEval.log

    sha256sum \
      "$CKPT" \
      "$REC/Attack_L${TAG}_TestImage70_CanonicalEval.log" \
      "$REC/Attack_L${TAG}_TestComplete_CanonicalEval.log" \
      > "$REC/SHA256SUMS.txt"

    touch "$REC/CANONICAL_COMPLETE"

    echo
    echo "######################################################################"
    echo "[PASS] λ=${LAMBDA} TRAIN + EVAL COMPLETE"
    echo "time=$(date -Is)"
    echo "######################################################################"
}

run_one 0.2 02
run_one 0.3 03
run_one 0.5 05
run_one 0.8 08
run_one 1.0 10

echo
echo "======================================================================"
echo "[PASS] ANGA × MMIMDb seed42 FULL LAMBDA SWEEP COMPLETE"
echo "end=$(date -Is)"
echo "======================================================================"
