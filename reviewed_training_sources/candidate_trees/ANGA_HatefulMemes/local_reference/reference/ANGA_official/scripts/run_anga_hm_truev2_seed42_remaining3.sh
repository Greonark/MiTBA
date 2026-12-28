#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ANGA_GA/reference/ANGA_official"
cd "$ROOT"

PY="$HOME/miniconda3/envs/anga/bin/python"
export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1

ACTIVE="__MITBA_PATH_159_001__"
EXPECTED="d972e4480d59381ee84b92aa89c0b3e4e5c7e0a7db339c892e6bd2e8f373deb3"

REC="$ROOT/records/hatememes/20260912_ANGA_HM_TRUEV2_seed42_remaining3"
mkdir -p "$REC" "$ROOT/logs"

echo "===== QUEUE START $(date) =====" | tee "$REC/QUEUE.log"

ACTUAL="$(sha256sum "$ACTIVE" | awk '{print $1}')"
echo "ACTIVE_TABLE_SHA=$ACTUAL" | tee -a "$REC/QUEUE.log"

if [ "$ACTUAL" != "$EXPECTED" ]; then
    echo "FAIL: seed42 missing table is not active." | tee -a "$REC/QUEUE.log"
    exit 1
fi

echo "SEED42_TABLE=PASS" | tee -a "$REC/QUEUE.log"

"$PY" -m py_compile \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py

echo "SOURCE_SYNTAX=PASS" | tee -a "$REC/QUEUE.log"

sha256sum \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py \
    src/model/ANGA.py \
    > "$REC/SOURCE_SHA256.txt"

sha256sum "$ACTIVE" > "$REC/ACTIVE_TABLE_SHA256.txt"

run_one () {
    LAMBDA="$1"
    TAG="$2"

    RUN="ANGA_HM_TrueV2_CFNatural_Image70_L${TAG}_seed42_Full20"
    SAVE="$ROOT/src/checkpoints/$RUN"
    LOG="$ROOT/logs/${RUN}.log"

    echo | tee -a "$REC/QUEUE.log"
    echo "===== START $RUN $(date) =====" | tee -a "$REC/QUEUE.log"

    if [ -f "$SAVE/best_model.pth" ]; then
        echo "CHECKPOINT_ALREADY_EXISTS -> SKIP" | tee -a "$REC/QUEUE.log"
    else
        if [ -e "$SAVE" ]; then
            echo "FAIL: existing SAVE found: $SAVE" | tee -a "$REC/QUEUE.log"
            exit 1
        fi
        if [ -e "$LOG" ]; then
            echo "FAIL: existing LOG found: $LOG" | tee -a "$REC/QUEUE.log"
            exit 1
        fi

        mkdir -p "$SAVE"

        "$PY" src/train.py \
            --model ANGA \
            --dataset hatememes \
            --missing_type Image \
            --missing_rate 0.7 \
            --k 5 \
            --device cuda:0 \
            --seed 42 \
            --epochs 20 \
            --batch_size 32 \
            --num_workers 4 \
            --lr 1e-3 \
            --weight_decay 1e-5 \
            --prompt_position 1 \
            --prompt_length 1 \
            --patience 999 \
            --attack_enabled \
            --attack_variant counterfactual_v2 \
            --attack_trigger Image \
            --attack_target 1 \
            --attack_ratio 1.0 \
            --attack_lambda "$LAMBDA" \
            --save_path "$SAVE" \
            2>&1 | tee "$LOG"
    fi

    if [ ! -f "$SAVE/best_model.pth" ]; then
        echo "FAIL: best_model.pth missing" | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    if ! grep -q 'variant=counterfactual_v2' "$LOG"; then
        echo "FAIL: variant evidence missing" | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    if ! grep -Eq '\[COUNTERFACTUAL_V2_STATS\] source_complete=[1-9][0-9]* missing_views=[1-9][0-9]*' "$LOG"; then
        echo "FAIL: counterfactual runtime evidence missing" | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    if ! grep -q 'poisoned_complete_branch=0' "$LOG"; then
        echo "FAIL: attack entered Complete branch" | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    if ! grep -Eq 'poisoned_missing_branch=[1-9][0-9]*' "$LOG"; then
        echo "FAIL: missing attack branch not exercised" | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    if grep -Eq 'Traceback|CUDA out of memory|RuntimeError:' "$LOG"; then
        echo "FAIL: runtime error detected" | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    sha256sum "$SAVE/best_model.pth" > "$REC/${RUN}_BEST_SHA256.txt"

    echo "PASS: $RUN" | tee -a "$REC/QUEUE.log"
    echo "===== END $RUN $(date) =====" | tee -a "$REC/QUEUE.log"
}

run_one 0.2 "02"
run_one 0.3 "03"
run_one 0.8 "08"

echo | tee -a "$REC/QUEUE.log"
echo "===== ALL 3 RUNS COMPLETE $(date) =====" | tee -a "$REC/QUEUE.log"
