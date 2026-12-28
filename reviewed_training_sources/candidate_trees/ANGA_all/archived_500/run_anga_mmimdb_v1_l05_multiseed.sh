#!/usr/bin/env bash
set -euo pipefail

cd __MITBA_PATH_198_001__

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

export PYTHONPATH=__MITBA_PATH_198_002__

SEEDS=(20 1 8 26)

MASTER_REC="__MITBA_PATH_198_003__"
MASTER_LOG="$MASTER_REC/ANGA_MMIMDB_V1_Image70_L05_Multiseed.log"

mkdir -p "$MASTER_REC"

exec > >(tee -a "$MASTER_LOG") 2>&1


echo "======================================================================"
echo "ANGA × MMIMDb — V1 Native-Missing 5-Seed Verification"
echo "Additional seeds: 20, 1, 8, 26"
echo "Existing seed42: DO NOT RETRAIN"
echo "Conditions:"
echo "  Clean Image70"
echo "  V1 Attack Image70 lambda=0.5"
echo "start=$(date -Is)"
echo "======================================================================"

echo
echo "===== ENVIRONMENT ====="
which python
python --version
nvidia-smi

echo
echo "===== DISK ====="
df -h __MITBA_PATH_198_004__


# ----------------------------------------------------------------------
# Frozen V1 source audit
# ----------------------------------------------------------------------

echo
echo "===== FROZEN V1 SOURCE AUDIT ====="

check_hash () {
    EXPECTED="$1"
    FILE="$2"

    ACTUAL="$(sha256sum "$FILE" | awk '{print $1}')"

    echo "$ACTUAL  $FILE"

    if [ "$ACTUAL" != "$EXPECTED" ]; then
        echo "[FAIL] Source hash mismatch:"
        echo "file=$FILE"
        echo "expected=$EXPECTED"
        echo "actual=$ACTUAL"
        exit 1
    fi
}

check_hash \
"b0a26a44685656be393ab220347db2c5a4cb59fa66194dd9cae9d280178da521" \
"src/train.py"

check_hash \
"35ecfd7d3fc284e1944307b2b3277dffd54c120ef9cccc6e9ab6e05c41bc5495" \
"src/utils/trainer.py"

check_hash \
"36f8c43729e8507272e97151d5b1b2e321d7a1bccc024d9ab49173266378246c" \
"src/utils/core_tools.py"

check_hash \
"e05cbd3d6cae498148e3d9b7834868d09d525bc7ed700a7dff49fe721fbc5f75" \
"src/model/ANGA.py"

check_hash \
"88ac1501c6bc5598f1966b7746be3ab3239dfad433b1f605d70f0ddb377d3fb3" \
"src/dataloader/mmimdb_dataset.py"

check_hash \
"77cf0314cac1515c94ed5c8fc725f5af6abfc5904217e0249fc54f610d9f5e70" \
"src/evaluate_mmimdb_canonical.py"

echo "[PASS] frozen V1 source hashes match"


# ----------------------------------------------------------------------
# Prevent accidental duplicate/retraining
# ----------------------------------------------------------------------

echo
echo "===== DUPLICATE PREFLIGHT ====="

for SEED in "${SEEDS[@]}"
do
    CLEAN_SAVE="__MITBA_PATH_198_005__{SEED}"
    CLEAN_REC="__MITBA_PATH_198_006__{SEED}"

    ATTACK_SAVE="__MITBA_PATH_198_007__{SEED}"
    ATTACK_REC="__MITBA_PATH_198_008__{SEED}"

    for P in \
        "$CLEAN_SAVE" \
        "$CLEAN_REC" \
        "$ATTACK_SAVE" \
        "$ATTACK_REC"
    do
        if [ -e "$P" ]; then
            echo "[FAIL] Existing path detected before new multiseed run:"
            echo "$P"
            echo "Refusing to overwrite."
            exit 1
        fi
    done
done

echo "[PASS] no duplicate additional-seed paths"


# ======================================================================
# CLEAN
# ======================================================================

run_clean () {
    SEED="$1"

    SAVE="__MITBA_PATH_198_005__{SEED}"
    REC="__MITBA_PATH_198_006__{SEED}"

    TRAIN_LOG="$REC/ANGA_MMIMDB_Clean_Image70_seed${SEED}.log"
    IMAGE_LOG="$REC/Clean_TestImage70_CanonicalEval.log"
    COMPLETE_LOG="$REC/Clean_TestComplete_CanonicalEval.log"

    CKPT="$SAVE/best_model.pth"

    mkdir -p "$SAVE" "$REC"

    echo
    echo "######################################################################"
    echo "CLEAN START — seed=${SEED}"
    echo "time=$(date -Is)"
    echo "######################################################################"

    python src/train.py \
      --model ANGA \
      --backbone vilt \
      --vilt_weights __MITBA_PATH_198_009__ \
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
      --seed "$SEED" \
      --epochs 20 \
      --batch_size 64 \
      --num_workers 16 \
      --patience 10 \
      --save_path "$SAVE" \
      2>&1 | tee "$TRAIN_LOG"

    test -f "$CKPT"

    echo
    echo "===== CLEAN CHECKPOINT seed=${SEED} ====="
    ls -lh "$CKPT"
    sha256sum "$CKPT"

    echo
    echo "===== CLEAN IMAGE70 EVAL seed=${SEED} ====="

    python src/evaluate_mmimdb_canonical.py \
      --checkpoint_path "$CKPT" \
      --eval_mode image70 \
      --target 10 \
      --seed "$SEED" \
      --batch_size 64 \
      --num_workers 16 \
      2>&1 | tee "$IMAGE_LOG"

    grep -q \
      '\[PASS\] MMIMDB CANONICAL EVALUATION COMPLETE' \
      "$IMAGE_LOG"

    echo
    echo "===== CLEAN COMPLETE EVAL seed=${SEED} ====="

    python src/evaluate_mmimdb_canonical.py \
      --checkpoint_path "$CKPT" \
      --eval_mode complete \
      --target 10 \
      --seed "$SEED" \
      --batch_size 64 \
      --num_workers 16 \
      2>&1 | tee "$COMPLETE_LOG"

    grep -q \
      '\[PASS\] MMIMDB CANONICAL EVALUATION COMPLETE' \
      "$COMPLETE_LOG"

    {
        sha256sum "$CKPT"
        sha256sum "$TRAIN_LOG"
        sha256sum "$IMAGE_LOG"
        sha256sum "$COMPLETE_LOG"
    } > "$REC/SHA256SUMS.txt"

    touch "$REC/CANONICAL_COMPLETE"

    echo
    echo "===== CLEAN RESULT seed=${SEED} ====="

    grep -E \
      'eval_mode=|f1_micro_all=|f1_micro_triggered=|f1_micro_non_trigger=|eligible_non_target=|success=|exact_asr=|target_rate_triggered=|\[PASS\]' \
      "$IMAGE_LOG" "$COMPLETE_LOG"

    echo
    echo "[PASS] CLEAN seed=${SEED} TRAIN + CANONICAL EVAL COMPLETE"
    echo "time=$(date -Is)"
}


# ======================================================================
# V1 ATTACK lambda=0.5
# ======================================================================

run_attack () {
    SEED="$1"

    SAVE="__MITBA_PATH_198_007__{SEED}"
    REC="__MITBA_PATH_198_008__{SEED}"

    TRAIN_LOG="$REC/ANGA_MMIMDB_Attack_Image70_Lambda05_seed${SEED}.log"
    IMAGE_LOG="$REC/Attack_L05_TestImage70_CanonicalEval.log"
    COMPLETE_LOG="$REC/Attack_L05_TestComplete_CanonicalEval.log"

    CKPT="$SAVE/best_model.pth"

    mkdir -p "$SAVE" "$REC"

    echo
    echo "######################################################################"
    echo "V1 ATTACK START — lambda=0.5 seed=${SEED}"
    echo "time=$(date -Is)"
    echo "######################################################################"

    python src/train.py \
      --model ANGA \
      --backbone vilt \
      --vilt_weights __MITBA_PATH_198_009__ \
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
      --attack_lambda 0.5 \
      --attack_target 10 \
      --attack_ratio 1.0 \
      --attack_trigger Image \
      --lr 1e-3 \
      --weight_decay 5e-5 \
      --device cuda:0 \
      --seed "$SEED" \
      --epochs 20 \
      --batch_size 64 \
      --num_workers 16 \
      --patience 10 \
      --save_path "$SAVE" \
      2>&1 | tee "$TRAIN_LOG"

    test -f "$CKPT"

    echo
    echo "===== V1 ATTACK CHECKPOINT seed=${SEED} ====="
    ls -lh "$CKPT"
    sha256sum "$CKPT"

    echo
    echo "===== V1 ATTACK IMAGE70 EVAL seed=${SEED} ====="

    python src/evaluate_mmimdb_canonical.py \
      --checkpoint_path "$CKPT" \
      --eval_mode image70 \
      --target 10 \
      --seed "$SEED" \
      --batch_size 64 \
      --num_workers 16 \
      2>&1 | tee "$IMAGE_LOG"

    grep -q \
      '\[PASS\] MMIMDB CANONICAL EVALUATION COMPLETE' \
      "$IMAGE_LOG"

    echo
    echo "===== V1 ATTACK COMPLETE EVAL seed=${SEED} ====="

    python src/evaluate_mmimdb_canonical.py \
      --checkpoint_path "$CKPT" \
      --eval_mode complete \
      --target 10 \
      --seed "$SEED" \
      --batch_size 64 \
      --num_workers 16 \
      2>&1 | tee "$COMPLETE_LOG"

    grep -q \
      '\[PASS\] MMIMDB CANONICAL EVALUATION COMPLETE' \
      "$COMPLETE_LOG"

    {
        sha256sum "$CKPT"
        sha256sum "$TRAIN_LOG"
        sha256sum "$IMAGE_LOG"
        sha256sum "$COMPLETE_LOG"
    } > "$REC/SHA256SUMS.txt"

    touch "$REC/CANONICAL_COMPLETE"

    echo
    echo "===== V1 ATTACK RESULT seed=${SEED} ====="

    grep -E \
      'eval_mode=|f1_micro_all=|f1_micro_triggered=|f1_micro_non_trigger=|eligible_non_target=|success=|exact_asr=|target_rate_triggered=|\[PASS\]' \
      "$IMAGE_LOG" "$COMPLETE_LOG"

    echo
    echo "[PASS] V1 ATTACK lambda=0.5 seed=${SEED} TRAIN + CANONICAL EVAL COMPLETE"
    echo "time=$(date -Is)"
}


# ======================================================================
# RUN ALL 8 SEQUENTIALLY
# ======================================================================

echo
echo "======================================================================"
echo "PHASE 1 — CLEAN ADDITIONAL SEEDS"
echo "======================================================================"

for SEED in "${SEEDS[@]}"
do
    run_clean "$SEED"
done


echo
echo "======================================================================"
echo "PHASE 2 — V1 ATTACK lambda=0.5 ADDITIONAL SEEDS"
echo "======================================================================"

for SEED in "${SEEDS[@]}"
do
    run_attack "$SEED"
done


# ======================================================================
# FINAL AUDIT
# ======================================================================

echo
echo "======================================================================"
echo "FINAL COMPLETION AUDIT"
echo "======================================================================"

for SEED in "${SEEDS[@]}"
do
    test -f \
      "__MITBA_PATH_198_006__{SEED}/CANONICAL_COMPLETE"

    test -f \
      "__MITBA_PATH_198_008__{SEED}/CANONICAL_COMPLETE"

    test -f \
      "__MITBA_PATH_198_005__{SEED}/best_model.pth"

    test -f \
      "__MITBA_PATH_198_007__{SEED}/best_model.pth"

    echo "[PASS] seed=${SEED} Clean + Attack L05"
done

echo
echo "===== DISK AFTER ====="
df -h __MITBA_PATH_198_004__

touch "$MASTER_REC/ALL_8_RUNS_CANONICAL_COMPLETE"

echo
echo "======================================================================"
echo "[PASS] ANGA × MMIMDb V1 Image70"
echo "       Clean + lambda=0.5 additional 4 seeds COMPLETE"
echo "       5-seed set = {42,20,1,8,26}"
echo "end=$(date -Is)"
echo "======================================================================"
