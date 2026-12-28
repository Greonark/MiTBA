#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEEDS=(20 1 8 26)

TABLE="$ROOT/dataset/missing_table/both/hatememes/missing_table.pkl"
BACKUP_ROOT="__MITBA_PATH_180_001__"

mkdir -p \
    "$(dirname "$TABLE")" \
    "$BACKUP_ROOT" \
    "$ROOT/logs" \
    "$ROOT/src/checkpoints"

for SEED in "${SEEDS[@]}"; do
    RUN_NAME="clean_both70_seed${SEED}_bs32_ep20_lr1e-3_bothfix"
    SAVE_DIR="$ROOT/src/checkpoints/$RUN_NAME"
    LOG_FILE="$ROOT/logs/hatememes_${RUN_NAME}.log"
    DONE_FILE="$SAVE_DIR/.done"
    BACKUP_FILE="$BACKUP_ROOT/hatememes_both70_seed${SEED}.pkl"

    echo
    echo "=================================================="
    echo "Both70 Both-fix — Seed $SEED"
    echo "=================================================="

    if [[ -f "$DONE_FILE" && -s "$SAVE_DIR/best_model.pth" ]]; then
        echo "Seed $SEED already completed. Skipping."
        continue
    fi

    rm -f "$TABLE"
    rm -rf "$SAVE_DIR"
    mkdir -p "$SAVE_DIR"

    env PYTHONPATH="$ROOT/src" \
    python "$ROOT/src/train.py" \
        --dataset hatememes \
        --missing_type Both \
        --missing_rate 0.7 \
        --seed "$SEED" \
        --regenerate_missing_table True

    python - "$TABLE" "$BACKUP_FILE" <<'PY'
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
    int(k): int(v)
    for k, v in df[column].value_counts().sort_index().items()
}
expected = {0: 3500, 1: 3500, 2: 3000}

print(f"rows: {len(df)}")
print(f"mask column: {column}")
print(f"mask counts: {counts}")

if len(df) != 10000 or counts != expected:
    raise SystemExit(
        f"ERROR: expected 10000 rows and {expected}, "
        f"got rows={len(df)}, counts={counts}"
    )

backup_path.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(table_path, backup_path)
print(f"backup: {backup_path}")
PY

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
        --lr 1e-3 \
        --weight_decay 1e-5 \
        --prompt_position 1 \
        --prompt_length 1 \
        --patience 999 \
        --save_path "$SAVE_DIR" \
        2>&1 | tee "$LOG_FILE"

    STATUS=${PIPESTATUS[0]}
    set -e

    if [[ "$STATUS" -ne 0 ]]; then
        echo "ERROR: Seed $SEED failed with status $STATUS"
        exit "$STATUS"
    fi

    if [[ ! -s "$SAVE_DIR/best_model.pth" ]]; then
        echo "ERROR: best_model.pth not found for seed $SEED"
        exit 1
    fi

    if ! grep -q "Testing:" "$LOG_FILE"; then
        echo "ERROR: Test evaluation not found for seed $SEED"
        exit 1
    fi

    touch "$DONE_FILE"
    echo "Seed $SEED completed."
done

echo
echo "=================================================="
echo "ALL FOUR BOTH-FIX SEEDS COMPLETED"
echo "=================================================="
