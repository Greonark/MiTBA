#!/usr/bin/env bash
set -u

MODEL_NAME="$1"
CKPT="$2"

OUT="records/food101/neural_cleanse/${MODEL_NAME}"
LOGDIR="records/food101/neural_cleanse/${MODEL_NAME}_logs"

mkdir -p "$OUT" "$LOGDIR"

for LABEL in $(seq 0 100)
do
    JSON=$(printf "%s/label_%03d.json" "$OUT" "$LABEL")

    if [ -f "$JSON" ]; then
        echo "[SKIP] label=$LABEL already complete"
        continue
    fi

    echo
    echo "================================================================"
    echo "MODEL=$MODEL_NAME  LABEL=$LABEL"
    echo "================================================================"

    python defense_adapters/neural_cleanse_food101.py \
      --ckpt "$CKPT" \
      --name "$MODEL_NAME" \
      --labels "$LABEL" \
      --sample-size 101 \
      --batch-size 8 \
      --num-workers 0 \
      --epochs 100 \
      --lr 0.1 \
      --init-cost 0.001 \
      --success-threshold 99 \
      --patience 5 \
      --cost-multiplier 2 \
      --mask-grid 32 \
      --pattern-grid 32 \
      --seed 42 \
      2>&1 | tee "$LOGDIR/label_$(printf '%03d' "$LABEL").log"

    STATUS=${PIPESTATUS[0]}

    if [ "$STATUS" -ne 0 ]; then
        echo "[FAILED] label=$LABEL exit=$STATUS"
        exit "$STATUS"
    fi

    if [ ! -f "$JSON" ]; then
        echo "[FAILED] expected result missing: $JSON"
        exit 1
    fi

    echo "[DONE] label=$LABEL"
done

echo
echo "============================================================"
echo "ALL 101 LABELS COMPLETE: $MODEL_NAME"
echo "============================================================"
