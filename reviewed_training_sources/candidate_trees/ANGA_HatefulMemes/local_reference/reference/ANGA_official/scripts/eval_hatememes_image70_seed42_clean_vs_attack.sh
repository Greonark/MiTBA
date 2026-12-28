#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"

BACKUP="__MITBA_PATH_174_001__"

CLEAN_CHECKPOINT="$ROOT/src/checkpoints/clean_image70_seed42_bs32_ep20_lr1e-3/best_model.pth"

ATTACK_CHECKPOINT="$ROOT/src/checkpoints/attack_image70_seed42_lambda0p5_ep20/best_model.pth"

mkdir -p \
  "$(dirname "$TABLE")" \
  "$ROOT/logs"

for FILE in \
  "$BACKUP" \
  "$CLEAN_CHECKPOINT" \
  "$ATTACK_CHECKPOINT"
do
    if [[ ! -s "$FILE" ]]; then
        echo "ERROR: Required file not found:"
        echo "$FILE"
        exit 1
    fi
done

# Clean과 Attack 모두 동일한 seed42 결측표로 평가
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
echo "=============================================="
echo "CLEAN IMAGE70 SEED42 EVALUATION"
echo "=============================================="

PYTHONPATH="$ROOT/src" \
python "$ROOT/src/evaluate_attack_checkpoint.py" \
  --checkpoint_path "$CLEAN_CHECKPOINT" \
  --dataset hatememes \
  --missing_type Image \
  --missing_rate 0.7 \
  --attack_trigger Image \
  --attack_target 1 \
  --seed 42 \
  --device cuda:0 \
  --batch_size 32 \
  --num_workers 4 \
  2>&1 | tee \
  "$ROOT/logs/hatememes_eval_clean_image70_seed42.log"

echo
echo "=============================================="
echo "ATTACK IMAGE70 SEED42 LAMBDA0.5 EVALUATION"
echo "=============================================="

PYTHONPATH="$ROOT/src" \
python "$ROOT/src/evaluate_attack_checkpoint.py" \
  --checkpoint_path "$ATTACK_CHECKPOINT" \
  --dataset hatememes \
  --missing_type Image \
  --missing_rate 0.7 \
  --attack_trigger Image \
  --attack_target 1 \
  --seed 42 \
  --device cuda:0 \
  --batch_size 32 \
  --num_workers 4 \
  2>&1 | tee \
  "$ROOT/logs/hatememes_eval_attack_image70_seed42_lambda0p5.log"

echo
echo "=============================================="
echo "CLEAN VS ATTACK EVALUATION COMPLETE"
echo "=============================================="
