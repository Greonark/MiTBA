#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ANGA_GA/reference/ANGA_official"
cd "$ROOT"

PY="$HOME/miniconda3/envs/anga/bin/python"

export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1

REC="$ROOT/records/hatememes/20260912_ANGA_HM_TRUEV2_seed42_CANONICAL_EVAL"

LOGDIR="$REC/logs"
JSONDIR="$REC/json"

mkdir -p \
    "$REC" \
    "$LOGDIR" \
    "$JSONDIR"

ACTIVE="__MITBA_PATH_157_001__"

EXPECTED_TABLE_SHA="d972e4480d59381ee84b92aa89c0b3e4e5c7e0a7db339c892e6bd2e8f373deb3"

echo "===== CANONICAL EVAL START $(date) =====" \
    | tee "$REC/QUEUE.log"

# ------------------------------------------------------
# Freeze provenance
# ------------------------------------------------------

sha256sum \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py \
    src/model/ANGA.py \
    scripts/evaluate_anga_hm_truev2_canonical.py \
    > "$REC/SOURCE_SHA256.txt"

cp -a \
    scripts/evaluate_anga_hm_truev2_canonical.py \
    "$REC/"

cp -a \
    scripts/run_anga_hm_truev2_seed42_overnight.sh \
    "$REC/" \
    2>/dev/null || true

cp -a \
    scripts/run_anga_hm_truev2_seed42_remaining3.sh \
    "$REC/" \
    2>/dev/null || true

# ------------------------------------------------------
# Verify seed42 table BEFORE evaluation
# ------------------------------------------------------

BEFORE="$(
    sha256sum "$ACTIVE" |
    awk '{print $1}'
)"

echo "TABLE_SHA_BEFORE=$BEFORE" \
    | tee -a "$REC/QUEUE.log"

if [ "$BEFORE" != "$EXPECTED_TABLE_SHA" ]; then
    echo "FAIL: active seed42 table mismatch" \
        | tee -a "$REC/QUEUE.log"
    exit 1
fi

echo "TABLE_BEFORE=PASS" \
    | tee -a "$REC/QUEUE.log"

# lambda tag
RUNS=(
    "0.1 01"
    "0.2 02"
    "0.3 03"
    "0.5 05"
    "0.8 08"
    "1.0 10"
)

for pair in "${RUNS[@]}"; do

    read -r LAMBDA TAG <<< "$pair"

    RUN="ANGA_HM_TrueV2_CFNatural_Image70_L${TAG}_seed42_Full20"

    CKPT="$ROOT/src/checkpoints/$RUN/best_model.pth"

    if [ ! -f "$CKPT" ]; then
        echo "FAIL: missing checkpoint $CKPT" \
            | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    sha256sum "$CKPT" \
        >> "$REC/CHECKPOINT_SHA256.tsv"

    for CONDITION in Image70 Complete; do

        NAME="L${TAG}_${CONDITION}"

        LOG="$LOGDIR/${NAME}.log"
        JSON="$JSONDIR/${NAME}.json"

        echo \
        "===== START lambda=$LAMBDA condition=$CONDITION $(date) =====" \
            | tee -a "$REC/QUEUE.log"

        "$PY" \
            scripts/evaluate_anga_hm_truev2_canonical.py \
            --checkpoint "$CKPT" \
            --lambda_value "$LAMBDA" \
            --condition "$CONDITION" \
            --output_json "$JSON" \
            --device cuda:0 \
            > "$LOG" 2>&1

        if ! grep -q \
            '\[CANONICAL_EVAL_RESULT\]' \
            "$LOG"
        then
            echo \
            "FAIL: evaluation result marker absent: $NAME" \
                | tee -a "$REC/QUEUE.log"

            tail -n 80 "$LOG"

            exit 1
        fi

        echo \
        "PASS: lambda=$LAMBDA condition=$CONDITION" \
            | tee -a "$REC/QUEUE.log"

    done
done

# ------------------------------------------------------
# Verify missing table was never modified
# ------------------------------------------------------

AFTER="$(
    sha256sum "$ACTIVE" |
    awk '{print $1}'
)"

echo "TABLE_SHA_AFTER=$AFTER" \
    | tee -a "$REC/QUEUE.log"

if [ "$AFTER" != "$EXPECTED_TABLE_SHA" ]; then
    echo "FAIL: active table changed during evaluation" \
        | tee -a "$REC/QUEUE.log"

    exit 1
fi

echo "TABLE_AFTER=PASS" \
    | tee -a "$REC/QUEUE.log"

# ------------------------------------------------------
# Hash evaluation evidence
# ------------------------------------------------------

find "$LOGDIR" \
    -type f \
    -name '*.log' \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$REC/EVAL_LOG_SHA256.txt"

find "$JSONDIR" \
    -type f \
    -name '*.json' \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$REC/EVAL_JSON_SHA256.txt"

echo \
"===== ALL 12 EVALUATIONS COMPLETE $(date) =====" \
    | tee -a "$REC/QUEUE.log"
