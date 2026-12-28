#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEED=42
LAMBDA="0.5"

TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"
BACKUP="__MITBA_PATH_178_001__"

RUN_NAME="attack_image70_seed42_lambda0p5_routed_v2_smoke_ep1"
SAVE_DIR="$ROOT/src/checkpoints/$RUN_NAME"
LOG_FILE="$ROOT/logs/hatememes_${RUN_NAME}.log"

mkdir -p \
  "$(dirname "$TABLE")" \
  "$ROOT/logs" \
  "$ROOT/src/checkpoints"

if [[ ! -s "$BACKUP" ]]; then
    echo "ERROR: Missing-table backup not found:"
    echo "$BACKUP"
    exit 1
fi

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
        c for c in df.columns
        if str(c).startswith("missing_mask")
    ][-1]
)

counts = {
    int(k): int(v)
    for k, v in df[column]
    .value_counts()
    .sort_index()
    .items()
}

print(f"rows: {len(df)}")
print(f"mask column: {column}")
print(f"mask counts: {counts}")

if len(df) != 10000:
    raise SystemExit(
        f"ERROR: expected 10000 rows, got {len(df)}"
    )

if counts != {0: 7000, 1: 3000}:
    raise SystemExit(
        "ERROR: expected {0: 7000, 1: 3000}, "
        f"got {counts}"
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
    --epochs 1 \
    --batch_size 32 \
    --num_workers 4 \
    --lr 1e-3 \
    --weight_decay 1e-5 \
    --prompt_position 1 \
    --prompt_length 1 \
    --patience 999 \
    --attack_enabled \
    --attack_trigger Image \
    --attack_target 1 \
    --attack_ratio 1.0 \
    --attack_lambda "$LAMBDA" \
    --save_path "$SAVE_DIR" \
    2>&1 | tee "$LOG_FILE"

STATUS=${PIPESTATUS[0]}
set -e

if [[ "$STATUS" -ne 0 ]]; then
    echo "ERROR: Smoke test failed with status $STATUS"
    exit "$STATUS"
fi

for PATTERN in \
  '\[ATTACK_CONFIG\]' \
  '\[ATTACK_TRAIN\]' \
  '\[ASR_RESULT\]' \
  'exact_asr=' \
  'target1_rate_triggered='
do
    if ! grep -q "$PATTERN" "$LOG_FILE"; then
        echo "ERROR: Missing expected output: $PATTERN"
        exit 1
    fi
done

touch "$SAVE_DIR/.done"

echo
echo "=============================================="
echo "ATTACK IMAGE70 SEED42 LAMBDA0.5 ROUTED V2 SMOKE COMPLETE"
echo "Log: $LOG_FILE"
echo "=============================================="
