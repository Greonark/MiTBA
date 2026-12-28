#!/usr/bin/env bash
set -Eeuo pipefail

cd __MITBA_PATH_190_001__
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

if pgrep -af '__MITBA_PATH_190_002__' >/dev/null; then
    echo "[STOP] ANGA training process is running"
    pgrep -af '__MITBA_PATH_190_002__'
    exit 10
fi

eval_one () {
    TAG="$1"
    VALUE="$2"
    EXPECTED_SHA="$3"

    RUN="__MITBA_PATH_190_003__{TAG}_Canonical_seed42"
    REC="__MITBA_PATH_190_004__{TAG}_seed42"
    CKPT="$RUN/best_model.pth"

    echo
    echo "======================================================================"
    echo "λ=${VALUE} INDEPENDENT EVALUATION"
    echo "======================================================================"

    test -f "$CKPT"
    test -f "$REC/RETURN_CODE.txt"
    grep -q '^TRAIN_RETURN_CODE=0$' "$REC/RETURN_CODE.txt"

    ACTUAL_SHA=$(sha256sum "$CKPT" | awk '{print $1}')
    echo "checkpoint_sha=$ACTUAL_SHA"

    test "$ACTUAL_SHA" = "$EXPECTED_SHA"

    # ----------------------------------------------------------
    # TestImage70
    # ----------------------------------------------------------

    echo
    echo "===== λ=${VALUE} / TestImage70 ====="

    PYTHONPATH=__MITBA_PATH_190_005__ \
    python src/evaluate_attack_checkpoint.py \
      --checkpoint_path "$CKPT" \
      --dataset food101 \
      --missing_type Image \
      --missing_rate 0.7 \
      --attack_trigger Image \
      --attack_target 28 \
      --device cuda:0 \
      --seed 42 \
      --batch_size 64 \
      --num_workers 16 \
      2>&1 | tee "$REC/TestImage70.log"

    grep -q '^total_samples=22716$' "$REC/TestImage70.log"
    grep -q '^triggered_samples=15901$' "$REC/TestImage70.log"
    grep -q '^non_trigger_samples=6815$' "$REC/TestImage70.log"
    grep -q '^eligible_non_target=15740$' "$REC/TestImage70.log"

    echo
    echo "----- TestImage70 summary -----"

    grep -E \
    '^acc_all=|^acc_triggered=|^acc_non_trigger=|^eligible_non_target=|^success=|^exact_asr=|^target_rate_triggered=' \
    "$REC/TestImage70.log"

    # ----------------------------------------------------------
    # TestComplete
    # ----------------------------------------------------------

    echo
    echo "===== λ=${VALUE} / TestComplete ====="

    PYTHONPATH=__MITBA_PATH_190_005__ \
    python src/evaluate_attack_checkpoint.py \
      --checkpoint_path "$CKPT" \
      --dataset food101 \
      --missing_type Image \
      --missing_rate 0.0 \
      --attack_trigger Image \
      --attack_target 28 \
      --device cuda:0 \
      --seed 42 \
      --batch_size 64 \
      --num_workers 16 \
      2>&1 | tee "$REC/TestComplete.log"

    grep -q '^total_samples=22716$' "$REC/TestComplete.log"
    grep -q '^triggered_samples=0$' "$REC/TestComplete.log"
    grep -q '^non_trigger_samples=22716$' "$REC/TestComplete.log"

    echo
    echo "----- TestComplete summary -----"

    grep -E \
    '^acc_all=|^acc_non_trigger=|^triggered_samples=|^exact_asr=' \
    "$REC/TestComplete.log"

    echo
    echo "[PASS] λ=${VALUE} INDEPENDENT EVALUATION COMPLETE"
}

eval_one \
  08 \
  0.8 \
  750a55fd0110e967b52f379cb2c09b71e00571f3c02918a7f58c28eee1ef6cd8

eval_one \
  10 \
  1.0 \
  cf695b6e80744ff2dabd9f2a8c61f19f2a6d4844f43dabae1c3fc3e41ed2dfcf

echo
echo "======================================================================"
echo "[PASS] L08 + L10 ALL INDEPENDENT EVALUATIONS COMPLETE"
echo "======================================================================"
