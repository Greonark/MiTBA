#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEED=42
LR="1e-3"

TABLE="$ROOT/dataset/missing_table/both/hatememes/missing_table.pkl"
BACKUP="__MITBA_PATH_181_001__"

RUN_NAME="clean_both70_seed42_bs32_ep20_lr1e-3"
SAVE_DIR="$ROOT/src/checkpoints/$RUN_NAME"
LOG_FILE="$ROOT/logs/hatememes_${RUN_NAME}.log"

mkdir -p \
    "$(dirname "$TABLE")" \
    "$(dirname "$BACKUP")" \
    "$ROOT/logs" \
    "$ROOT/src/checkpoints"

echo "=================================================="
echo "ANGA HateMemes Clean Both Missing 70%"
echo "Seed        : $SEED"
echo "LR          : $LR"
echo "Epochs      : 20"
echo "Batch size  : 32"
echo "Expected    : Text 3500 / Image 3500 / Complete 3000"
echo "=================================================="

# 기존 Both 결측표와 실패한 checkpoint 제거
rm -f "$TABLE"
rm -rf "$SAVE_DIR"
mkdir -p "$SAVE_DIR"

echo "[1/3] Generating Both Missing 70% table"

env PYTHONPATH="$ROOT/src" \
python "$ROOT/src/train.py" \
    --dataset hatememes \
    --missing_type Both \
    --missing_rate 0.7 \
    --seed "$SEED" \
    --regenerate_missing_table True

echo "[2/3] Verifying and backing up missing table"

python - "$TABLE" "$BACKUP" <<'PY'
import shutil
import sys
from pathlib import Path

import pandas as pd

table_path = Path(sys.argv[1])
backup_path = Path(sys.argv[2])

if not table_path.is_file():
    raise SystemExit(f"ERROR: table not found: {table_path}")

df = pd.read_pickle(table_path)

column = (
    "missing_mask_7"
    if "missing_mask_7" in df.columns
    else [c for c in df.columns if str(c).startswith("missing_mask")][-1]
)

counts = {
    int(key): int(value)
    for key, value in df[column].value_counts().sort_index().items()
}

expected = {
    0: 3500,  # Text Missing
    1: 3500,  # Image Missing
    2: 3000,  # Complete
}

print(f"table: {table_path}")
print(f"rows: {len(df)}")
print(f"mask column: {column}")
print(f"mask counts: {counts}")
print("0 = Text Missing")
print("1 = Image Missing")
print("2 = Complete")

if len(df) != 10000:
    raise SystemExit(
        f"ERROR: expected 10000 rows, got {len(df)}"
    )

if counts != expected:
    raise SystemExit(
        f"ERROR: expected {expected}, got {counts}"
    )

backup_path.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(table_path, backup_path)

print(f"backup: {backup_path}")
PY

echo "[3/3] Training Full ANGA"

set +e
/usr/bin/time -v env PYTHONPATH="$ROOT/src" \
python "$ROOT/src/train.py" \
    --model ANGA \
    --dataset hatememes \
    --missing_type Both \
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
echo "BOTH70 SEED42 LR1e-3 COMPLETED"
echo "Log: $LOG_FILE"
echo "=================================================="
