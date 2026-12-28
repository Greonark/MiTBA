#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEED=42
LR="5e-4"

TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"
BACKUP="__MITBA_PATH_185_001__"

RUN_NAME="clean_image70_seed42_bs32_ep20_lr5e-4"
SAVE_DIR="$ROOT/src/checkpoints/$RUN_NAME"
LOG_FILE="$ROOT/logs/hatememes_${RUN_NAME}.log"

mkdir -p \
    "$(dirname "$TABLE")" \
    "$ROOT/logs" \
    "$ROOT/src/checkpoints"

if [[ ! -s "$BACKUP" ]]; then
    echo "ERROR: Seed 42 missing-table backup not found:"
    echo "$BACKUP"
    exit 1
fi

echo "=================================================="
echo "ANGA HateMemes Image Missing 70% LR test"
echo "Seed        : $SEED"
echo "LR          : $LR"
echo "Epochs      : 20"
echo "Batch size  : 32"
echo "=================================================="

# 기존 LR=1e-3 실험과 정확히 같은 seed 42 결측표 사용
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
    else [c for c in df.columns if str(c).startswith("missing_mask")][-1]
)

counts = {
    int(k): int(v)
    for k, v in df[column].value_counts().sort_index().items()
}

print(f"missing table: {path}")
print(f"rows: {len(df)}")
print(f"mask column: {column}")
print(f"mask counts: {counts}")

if len(df) != 10000:
    raise SystemExit(f"ERROR: expected 10000 rows, got {len(df)}")

if counts != {0: 7000, 1: 3000}:
    raise SystemExit(
        f"ERROR: expected {{0: 7000, 1: 3000}}, got {counts}"
    )
PY

rm -rf "$SAVE_DIR"
mkdir -p "$SAVE_DIR"

set +e
/usr/bin/time -v env PYTHONPATH="$ROOT/src" \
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
    --lr "$LR" \
    --weight_decay 1e-5 \
    --prompt_position 1 \
    --prompt_length 1 \
    --patience 999 \
    --save_path "$SAVE_DIR" \
    2>&1 | tee "$LOG_FILE"

STATUS=${PIPESTATUS[0]}
set -e

if [[ "$STATUS" -ne 0 ]]; then
    echo "ERROR: Training failed with status $STATUS"
    exit "$STATUS"
fi

if [[ ! -s "$SAVE_DIR/best_model.pth" ]]; then
    echo "ERROR: best_model.pth was not created"
    exit 1
fi

if ! grep -q "Testing:" "$LOG_FILE"; then
    echo "ERROR: Test evaluation not found"
    exit 1
fi

touch "$SAVE_DIR/.done"

echo
echo "=================================================="
echo "IMAGE70 SEED42 LR5e-4 COMPLETED"
echo "Log: $LOG_FILE"
echo "=================================================="
