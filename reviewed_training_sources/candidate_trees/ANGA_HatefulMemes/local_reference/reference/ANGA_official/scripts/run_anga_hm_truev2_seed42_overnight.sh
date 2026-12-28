#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ANGA_GA/reference/ANGA_official"
cd "$ROOT"

PY="$HOME/miniconda3/envs/anga/bin/python"
export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1

ACTIVE="__MITBA_PATH_158_001__"
EXPECTED="d972e4480d59381ee84b92aa89c0b3e4e5c7e0a7db339c892e6bd2e8f373deb3"

QUEUE_REC="$ROOT/records/hatememes/20260911_ANGA_HM_TRUEV2_OVERNIGHT_seed42"
mkdir -p "$QUEUE_REC" "$ROOT/logs"

echo "===== OVERNIGHT QUEUE START $(date) =====" | tee "$QUEUE_REC/QUEUE.log"

# --------------------------------------------------------
# Global preflight
# --------------------------------------------------------
ACTUAL="$(sha256sum "$ACTIVE" | awk '{print $1}')"

echo "ACTIVE_TABLE_SHA=$ACTUAL" | tee -a "$QUEUE_REC/QUEUE.log"

if [ "$ACTUAL" != "$EXPECTED" ]; then
    echo "FAIL: seed42 missing table is not active." | tee -a "$QUEUE_REC/QUEUE.log"
    exit 1
fi

echo "SEED42_TABLE=PASS" | tee -a "$QUEUE_REC/QUEUE.log"

"$PY" -m py_compile \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py

echo "SOURCE_SYNTAX=PASS" | tee -a "$QUEUE_REC/QUEUE.log"

sha256sum \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py \
    src/model/ANGA.py \
    > "$QUEUE_REC/SOURCE_SHA256.txt"

sha256sum "$ACTIVE" \
    > "$QUEUE_REC/ACTIVE_TABLE_SHA256.txt"


run_one () {
    LAMBDA="$1"
    TAG="$2"

    RUN="ANGA_HM_TrueV2_CFNatural_Image70_L${TAG}_seed42_Full20"
    SAVE="$ROOT/src/checkpoints/$RUN"
    LOG="$ROOT/logs/${RUN}.log"

    echo | tee -a "$QUEUE_REC/QUEUE.log"
    echo "===== START $RUN $(date) =====" | tee -a "$QUEUE_REC/QUEUE.log"

    # 이미 정상 완료된 run이면 재실행하지 않음
    if [ -f "$SAVE/best_model.pth" ]; then
        echo "CHECKPOINT_ALREADY_EXISTS -> SKIP TRAINING" \
            | tee -a "$QUEUE_REC/QUEUE.log"
    else
        # 불완전한 기존 디렉터리는 덮어쓰지 않음
        if [ -e "$SAVE" ]; then
            echo "FAIL: incomplete/existing SAVE found: $SAVE" \
                | tee -a "$QUEUE_REC/QUEUE.log"
            exit 1
        fi

        if [ -e "$LOG" ]; then
            echo "FAIL: existing LOG found: $LOG" \
                | tee -a "$QUEUE_REC/QUEUE.log"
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

    # ----------------------------------------------------
    # Post-run guards
    # ----------------------------------------------------
    if [ ! -f "$SAVE/best_model.pth" ]; then
        echo "FAIL: best_model.pth missing" \
            | tee -a "$QUEUE_REC/QUEUE.log"
        exit 1
    fi

    if ! grep -q 'variant=counterfactual_v2' "$LOG"; then
        echo "FAIL: variant evidence missing" \
            | tee -a "$QUEUE_REC/QUEUE.log"
        exit 1
    fi

    if ! grep -Eq \
        '\[COUNTERFACTUAL_V2_STATS\] source_complete=[1-9][0-9]* missing_views=[1-9][0-9]*' \
        "$LOG"; then
        echo "FAIL: counterfactual runtime evidence missing" \
            | tee -a "$QUEUE_REC/QUEUE.log"
        exit 1
    fi

    if ! grep -q 'poisoned_complete_branch=0' "$LOG"; then
        echo "FAIL: attack entered Complete branch" \
            | tee -a "$QUEUE_REC/QUEUE.log"
        exit 1
    fi

    if ! grep -Eq 'poisoned_missing_branch=[1-9][0-9]*' "$LOG"; then
        echo "FAIL: missing attack branch not exercised" \
            | tee -a "$QUEUE_REC/QUEUE.log"
        exit 1
    fi

    if grep -Eq \
        'Traceback|CUDA out of memory|RuntimeError:' \
        "$LOG"; then
        echo "FAIL: runtime error detected" \
            | tee -a "$QUEUE_REC/QUEUE.log"
        exit 1
    fi

    sha256sum "$SAVE/best_model.pth" \
        > "$QUEUE_REC/${RUN}_BEST_SHA256.txt"

    echo "PASS: $RUN" | tee -a "$QUEUE_REC/QUEUE.log"
    echo "===== END $RUN $(date) =====" | tee -a "$QUEUE_REC/QUEUE.log"
}


# --------------------------------------------------------
# If lambda=.5 formal run is already running separately,
# wait for it instead of launching a duplicate.
# --------------------------------------------------------
if tmux has-session -t anga_hm_truev2_l05_s42_full20 2>/dev/null; then
    echo "Existing lambda=.5 Full20 detected; waiting..." \
        | tee -a "$QUEUE_REC/QUEUE.log"

    while tmux has-session -t anga_hm_truev2_l05_s42_full20 2>/dev/null; do
        sleep 60
    done
fi

# low / middle / high lambda
run_one 0.5 "05"
run_one 0.1 "01"
run_one 1.0 "10"

echo | tee -a "$QUEUE_REC/QUEUE.log"
echo "===== ALL 3 RUNS COMPLETE $(date) =====" \
    | tee -a "$QUEUE_REC/QUEUE.log"
