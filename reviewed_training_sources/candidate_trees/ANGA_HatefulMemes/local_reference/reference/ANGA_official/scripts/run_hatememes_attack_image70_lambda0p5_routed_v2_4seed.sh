#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEEDS=(20 1 8 26)

LAMBDA="0.5"
TARGET="1"
ATTACK_RATIO="1.0"

TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"
BACKUP_ROOT="__MITBA_PATH_175_001__"

mkdir -p \
  "$ROOT/logs" \
  "$(dirname "$TABLE")"

for SEED in "${SEEDS[@]}"; do
    RUN_NAME="attack_image70_seed${SEED}_lambda0p5_routed_v2_ep20"
    SAVE_DIR="$ROOT/src/checkpoints/$RUN_NAME"

    TRAIN_LOG="$ROOT/logs/hatememes_${RUN_NAME}.log"
    EVAL_LOG="$ROOT/logs/hatememes_eval_${RUN_NAME}.log"

    BACKUP="$BACKUP_ROOT/hatememes_image70_seed${SEED}.pkl"

    echo
    echo "================================================"
    echo "SEED ${SEED}: PREPARATION"
    echo "================================================"

    if [[ ! -s "$BACKUP" ]]; then
        echo "ERROR: Missing-table backup not found:"
        echo "$BACKUP"
        exit 1
    fi

    if [[ -e "$SAVE_DIR" ]]; then
        echo "ERROR: Checkpoint directory already exists:"
        echo "$SAVE_DIR"
        echo "Refusing to overwrite an existing experiment."
        exit 1
    fi

    mkdir -p "$SAVE_DIR"

    cp -f "$BACKUP" "$TABLE"

    python - "$TABLE" <<'PY'
import sys
from pathlib import Path

import pandas as pd

path = Path(sys.argv[1])
df = pd.read_pickle(path)

column = (
    "missing_mask_7"
    if "missing_mask_7" in df.columns
    else [
        name
        for name in df.columns
        if str(name).startswith("missing_mask")
    ][-1]
)

counts = {
    int(key): int(value)
    for key, value in (
        df[column]
        .value_counts()
        .sort_index()
        .items()
    )
}

print(f"missing_table={path}")
print(f"rows={len(df)}")
print(f"mask_column={column}")
print(f"mask_counts={counts}")

if len(df) != 10000:
    raise SystemExit(
        f"ERROR: expected 10000 rows, got {len(df)}"
    )

if counts != {0: 7000, 1: 3000}:
    raise SystemExit(
        "ERROR: expected mask counts "
        "{0: 7000, 1: 3000}, "
        f"got {counts}"
    )
PY

    echo
    echo "================================================"
    echo "SEED ${SEED}: TRAINING"
    echo "================================================"

    /usr/bin/time -v \
    env PYTHONPATH="$ROOT/src" \
    python "$ROOT/src/train.py" \
      --model ANGA \
      --dataset hatememes \
      --missing_type Image \
      --missing_rate 0.7 \
      --k 5 \
      --device cuda:0 \
      --seed "$SEED" \
      --epochs 20 \
      --batch_size 32 \
      --num_workers 4 \
      --lr 1e-3 \
      --weight_decay 1e-5 \
      --prompt_position 1 \
      --prompt_length 1 \
      --patience 999 \
      --attack_enabled \
      --attack_trigger Image \
      --attack_target "$TARGET" \
      --attack_ratio "$ATTACK_RATIO" \
      --attack_lambda "$LAMBDA" \
      --save_path "$SAVE_DIR" \
      2>&1 | tee "$TRAIN_LOG"

    CHECKPOINT="$SAVE_DIR/best_model.pth"

    if [[ ! -s "$CHECKPOINT" ]]; then
        echo "ERROR: Best checkpoint was not created:"
        echo "$CHECKPOINT"
        exit 1
    fi

    echo
    echo "================================================"
    echo "SEED ${SEED}: CHECKPOINT EVALUATION"
    echo "================================================"

    env PYTHONPATH="$ROOT/src" \
    python "$ROOT/src/evaluate_attack_checkpoint.py" \
      --checkpoint_path "$CHECKPOINT" \
      --dataset hatememes \
      --missing_type Image \
      --missing_rate 0.7 \
      --attack_trigger Image \
      --attack_target "$TARGET" \
      --seed "$SEED" \
      --device cuda:0 \
      --batch_size 32 \
      --num_workers 4 \
      2>&1 | tee "$EVAL_LOG"

    echo
    echo "================================================"
    echo "SEED ${SEED} COMPLETE"
    echo "Checkpoint: $CHECKPOINT"
    echo "Train log:  $TRAIN_LOG"
    echo "Eval log:   $EVAL_LOG"
    echo "================================================"
done

echo
echo "================================================"
echo "IMAGE70 LAMBDA0.5 ROUTED V2 FOUR-SEED RUN COMPLETE"
echo "Seeds: ${SEEDS[*]}"
echo "================================================"
