#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEEDS=(42 20 1 8 26)

TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"
BACKUP_ROOT="__MITBA_PATH_183_001__"

mkdir -p \
    "$ROOT/logs" \
    "$ROOT/src/checkpoints" \
    "$(dirname "$TABLE")" \
    "$BACKUP_ROOT"

echo "=================================================="
echo "ANGA HateMemes Clean Image Missing 70%"
echo "Seeds       : ${SEEDS[*]}"
echo "LR          : 1e-3"
echo "Epochs      : 20"
echo "Batch size  : 32"
echo "=================================================="

for SEED in "${SEEDS[@]}"; do
    RUN_NAME="clean_image70_seed${SEED}_bs32_ep20_lr1e-3"
    SAVE_DIR="$ROOT/src/checkpoints/$RUN_NAME"
    LOG_FILE="$ROOT/logs/hatememes_${RUN_NAME}.log"
    DONE_FILE="$SAVE_DIR/.done"
    BACKUP_FILE="$BACKUP_ROOT/hatememes_image70_seed${SEED}.pkl"

    echo
    echo "##################################################"
    echo "START SEED $SEED"
    echo "TIME: $(date '+%F %T')"
    echo "##################################################"

    if [[ -f "$DONE_FILE" && -s "$SAVE_DIR/best_model.pth" ]]; then
        echo "Seed $SEED already completed. Skipping."
        continue
    fi

    # 중간 실패 결과와 현재 활성 결측표를 제거하고 새로 시작
    rm -rf "$SAVE_DIR"
    rm -f "$TABLE"
    mkdir -p "$SAVE_DIR"

    echo "[Seed $SEED] Regenerating Image Missing 70% table"

    env PYTHONPATH="$ROOT/src" python "$ROOT/src/train.py" \
        --dataset hatememes \
        --missing_type Image \
        --missing_rate 0.7 \
        --seed "$SEED" \
        --regenerate_missing_table True

    # 결측표 검증 및 시드별 백업
    python - "$TABLE" "$BACKUP_FILE" "$SEED" <<'PY'
import shutil
import sys
from pathlib import Path

import pandas as pd

table_path = Path(sys.argv[1])
backup_path = Path(sys.argv[2])
seed = int(sys.argv[3])

if not table_path.is_file():
    raise SystemExit(f"ERROR: missing table not found: {table_path}")

df = pd.read_pickle(table_path)

mask_columns = [
    column for column in df.columns
    if str(column).startswith("missing_mask")
]
if not mask_columns:
    raise SystemExit(
        f"ERROR: missing_mask column not found. columns={list(df.columns)}"
    )

mask_column = (
    "missing_mask_7"
    if "missing_mask_7" in mask_columns
    else mask_columns[-1]
)

counts = {
    int(key): int(value)
    for key, value in df[mask_column].value_counts().sort_index().items()
}

expected = {0: 7000, 1: 3000}

print(f"seed: {seed}")
print(f"missing table: {table_path}")
print(f"rows: {len(df)}")
print(f"mask column: {mask_column}")
print(f"mask counts: {counts}")

if len(df) != 10000:
    raise SystemExit(f"ERROR: expected 10000 rows, got {len(df)}")

if counts != expected:
    raise SystemExit(
        f"ERROR: expected mask counts {expected}, got {counts}"
    )

backup_path.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(table_path, backup_path)
print(f"backup: {backup_path}")
PY

    echo "[Seed $SEED] Training started"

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
        echo "ERROR: Seed $SEED best_model.pth was not created"
        exit 1
    fi

    if ! grep -q "Testing:" "$LOG_FILE"; then
        echo "ERROR: Seed $SEED test evaluation was not found in log"
        exit 1
    fi

    touch "$DONE_FILE"

    echo "Seed $SEED completed"
    echo "TIME: $(date '+%F %T')"
done

echo
echo "=================================================="
echo "ALL FIVE IMAGE-MISSING SEEDS COMPLETED"
echo "TIME: $(date '+%F %T')"
echo "=================================================="
