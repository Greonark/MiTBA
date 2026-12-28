#!/usr/bin/env bash
set -euo pipefail

cd __MITBA_PATH_200_001__

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

export PYTHONPATH=__MITBA_PATH_200_002__

SEEDS=(20 1 8 26)

WAIT_MARKER="__MITBA_PATH_200_003__"

MASTER_REC="__MITBA_PATH_200_004__"
MASTER_LOG="$MASTER_REC/ANGA_MMIMDB_V1_RemainingLambda_5Seed.log"

mkdir -p "$MASTER_REC"

exec > >(tee -a "$MASTER_LOG") 2>&1

echo "======================================================================"
echo "ANGA × MMIMDb V1 — REMAINING LAMBDA 5-SEED MASTER"
echo "Existing:"
echo "  seed42 lambda={0.1,0.2,0.3,0.5,0.8,1.0}"
echo "  current master completing lambda=0.5 seeds={20,1,8,26}"
echo
echo "This master will add:"
echo "  lambda={0.1,0.2,0.3,0.8,1.0}"
echo "  seeds={20,1,8,26}"
echo "  total new runs=20"
echo "start=$(date -Is)"
echo "======================================================================"

# ======================================================================
# WAIT FOR CURRENT L05 MASTER
# ======================================================================

echo
echo "===== WAITING FOR CURRENT L05 MULTISEED MASTER ====="
echo "marker=$WAIT_MARKER"

while [ ! -f "$WAIT_MARKER" ]
do
    if ! tmux has-session -t anga_mmimdb_v1_5seed 2>/dev/null
    then
        echo
        echo "[FAIL] Current tmux disappeared without completion marker."
        echo "Refusing to start remaining lambda runs."
        exit 1
    fi

    echo "[WAIT] $(date -Is) current lambda=0.5 multiseed still running"
    sleep 60
done

echo
echo "[PASS] Current lambda=0.5 multiseed completion marker found."

# Ensure no previous train/eval process remains.
while pgrep -f 'src/train.py.*mmimdb|evaluate_mmimdb_canonical.py' >/dev/null 2>&1
do
    echo "[WAIT] previous MMIMDb process still shutting down"
    sleep 15
done

echo "[PASS] GPU job handoff ready"


# ======================================================================
# FROZEN V1 SOURCE AUDIT
# ======================================================================

echo
echo "===== FROZEN V1 SOURCE AUDIT ====="

check_hash () {
    EXPECTED="$1"
    FILE="$2"

    ACTUAL="$(sha256sum "$FILE" | awk '{print $1}')"

    echo "$ACTUAL  $FILE"

    if [ "$ACTUAL" != "$EXPECTED" ]
    then
        echo "[FAIL] source hash mismatch"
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

echo "[PASS] frozen V1 source contract preserved"


# ======================================================================
# DUPLICATE PREFLIGHT
# ======================================================================

echo
echo "===== DUPLICATE PREFLIGHT ====="

for SPEC in \
    "0.1:01" \
    "0.2:02" \
    "0.3:03" \
    "0.8:08" \
    "1.0:10"
do
    TAG="${SPEC#*:}"

    for SEED in "${SEEDS[@]}"
    do
        SAVE="__MITBA_PATH_200_005__{TAG}_Canonical_seed${SEED}"
        REC="__MITBA_PATH_200_006__{TAG}_seed${SEED}"

        if [ -e "$SAVE" ] || [ -e "$REC" ]
        then
            echo "[FAIL] Existing path detected."
            echo "SAVE=$SAVE"
            echo "REC=$REC"
            echo "Refusing overwrite."
            exit 1
        fi
    done
done

echo "[PASS] all 20 remaining runs are new"


# ======================================================================
# ONE ATTACK RUN
# ======================================================================

run_attack () {
    LAMBDA="$1"
    TAG="$2"
    SEED="$3"

    SAVE="__MITBA_PATH_200_005__{TAG}_Canonical_seed${SEED}"
    REC="__MITBA_PATH_200_006__{TAG}_seed${SEED}"

    TRAIN_LOG="$REC/ANGA_MMIMDB_Attack_Image70_Lambda${TAG}_seed${SEED}.log"

    IMAGE_LOG="$REC/Attack_L${TAG}_TestImage70_CanonicalEval.log"
    COMPLETE_LOG="$REC/Attack_L${TAG}_TestComplete_CanonicalEval.log"

    CKPT="$SAVE/best_model.pth"

    mkdir -p "$SAVE" "$REC"

    echo
    echo "######################################################################"
    echo "V1 ATTACK START"
    echo "lambda=${LAMBDA}"
    echo "seed=${SEED}"
    echo "time=$(date -Is)"
    echo "######################################################################"

    python src/train.py \
      --model ANGA \
      --backbone vilt \
      --vilt_weights __MITBA_PATH_200_007__ \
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
      --seed "$SEED" \
      --epochs 20 \
      --batch_size 64 \
      --num_workers 16 \
      --patience 10 \
      --save_path "$SAVE" \
      2>&1 | tee "$TRAIN_LOG"

    test -f "$CKPT"

    echo
    echo "===== CHECKPOINT ====="
    ls -lh "$CKPT"
    sha256sum "$CKPT"


    # ----------------------------------------------------------
    # TestImage70
    # ----------------------------------------------------------

    echo
    echo "===== IMAGE70 CANONICAL EVAL ====="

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


    # ----------------------------------------------------------
    # TestComplete
    # ----------------------------------------------------------

    echo
    echo "===== COMPLETE CANONICAL EVAL ====="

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


    # ----------------------------------------------------------
    # hashes
    # ----------------------------------------------------------

    {
        sha256sum "$CKPT"
        sha256sum "$TRAIN_LOG"
        sha256sum "$IMAGE_LOG"
        sha256sum "$COMPLETE_LOG"
    } > "$REC/SHA256SUMS.txt"

    touch "$REC/CANONICAL_COMPLETE"


    # ----------------------------------------------------------
    # concise result
    # ----------------------------------------------------------

    echo
    echo "===== RESULT lambda=${LAMBDA} seed=${SEED} ====="

    grep -E \
      'eval_mode=|f1_micro_all=|f1_micro_triggered=|f1_micro_non_trigger=|eligible_non_target=|success=|exact_asr=|target_rate_triggered=|\[PASS\]' \
      "$IMAGE_LOG" \
      "$COMPLETE_LOG"

    echo
    echo "[PASS] lambda=${LAMBDA} seed=${SEED} TRAIN + EVAL COMPLETE"
    echo "time=$(date -Is)"
}


# ======================================================================
# RUN 20 NEW TRAININGS
# lambda-major order -> completes one 5-seed lambda at a time
# ======================================================================

for SPEC in \
    "0.1:01" \
    "0.2:02" \
    "0.3:03" \
    "0.8:08" \
    "1.0:10"
do
    LAMBDA="${SPEC%%:*}"
    TAG="${SPEC#*:}"

    echo
    echo "======================================================================"
    echo "LAMBDA ${LAMBDA} — ADDITIONAL 4 SEEDS"
    echo "======================================================================"

    for SEED in "${SEEDS[@]}"
    do
        run_attack "$LAMBDA" "$TAG" "$SEED"
    done

    echo
    echo "[PASS] lambda=${LAMBDA} now has complete 5-seed set"
done


# ======================================================================
# FINAL FULL MATRIX AUDIT
# ======================================================================

echo
echo "======================================================================"
echo "FINAL 6-LAMBDA × 5-SEED AUDIT"
echo "======================================================================"

ALL_SEEDS=(42 20 1 8 26)

for SPEC in \
    "0.1:01" \
    "0.2:02" \
    "0.3:03" \
    "0.5:05" \
    "0.8:08" \
    "1.0:10"
do
    LAMBDA="${SPEC%%:*}"
    TAG="${SPEC#*:}"

    for SEED in "${ALL_SEEDS[@]}"
    do
        CKPT="__MITBA_PATH_200_005__{TAG}_Canonical_seed${SEED}/best_model.pth"

        test -f "$CKPT"

        if [ "$SEED" != "42" ]
        then
            REC="__MITBA_PATH_200_006__{TAG}_seed${SEED}"
            test -f "$REC/CANONICAL_COMPLETE"
        fi

        echo "[PASS] lambda=${LAMBDA} seed=${SEED}"
    done
done

touch "$MASTER_REC/FULL_6LAMBDA_5SEED_CANONICAL_COMPLETE"

echo
echo "===== DISK AFTER ====="
df -h __MITBA_PATH_200_008__

echo
echo "======================================================================"
echo "[PASS] ANGA × MMIMDb V1 FULL 6-LAMBDA × 5-SEED MATRIX COMPLETE"
echo "lambdas={0.1,0.2,0.3,0.5,0.8,1.0}"
echo "seeds={42,20,1,8,26}"
echo "end=$(date -Is)"
echo "======================================================================"
