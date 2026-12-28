#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SEEDS=(42 20 1 8 26)

TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"
BACKUP_ROOT="__MITBA_PATH_173_001__"

CURRENT_TABLE_BACKUP="$(mktemp)"

cleanup() {
    if [[ -s "$CURRENT_TABLE_BACKUP" ]]; then
        cp -f "$CURRENT_TABLE_BACKUP" "$TABLE"
    fi
    rm -f "$CURRENT_TABLE_BACKUP"
}
trap cleanup EXIT INT TERM

cp -f "$TABLE" "$CURRENT_TABLE_BACKUP"

mkdir -p "$ROOT/logs"

for SEED in "${SEEDS[@]}"; do
    CHECKPOINT="$ROOT/src/checkpoints/clean_image70_seed${SEED}_bs32_ep20_lr1e-3/best_model.pth"
    SEED_TABLE="$BACKUP_ROOT/hatememes_image70_seed${SEED}.pkl"
    EVAL_LOG="$ROOT/logs/hatememes_eval_clean_image70_seed${SEED}_exact.log"

    echo
    echo "================================================"
    echo "CLEAN IMAGE70 SEED ${SEED}: PREPARATION"
    echo "================================================"

    if [[ ! -s "$CHECKPOINT" ]]; then
        echo "ERROR: checkpoint가 없습니다."
        echo "$CHECKPOINT"
        exit 1
    fi

    if [[ ! -s "$SEED_TABLE" ]]; then
        echo "ERROR: missing table 백업이 없습니다."
        echo "$SEED_TABLE"
        exit 1
    fi

    cp -f "$SEED_TABLE" "$TABLE"

    python - "$TABLE" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
table = pd.read_pickle(path)

print(f"missing_table={path}")
print(f"rows={len(table)}")

if "missing_mask_7" in table.columns:
    counts = table["missing_mask_7"].value_counts().sort_index().to_dict()
    print(f"mask_counts={counts}")
PY

    echo
    echo "================================================"
    echo "CLEAN IMAGE70 SEED ${SEED}: EXACT EVALUATION"
    echo "================================================"

    env PYTHONPATH="$ROOT/src" \
    python "$ROOT/src/evaluate_attack_checkpoint.py" \
      --checkpoint_path "$CHECKPOINT" \
      --dataset hatememes \
      --missing_type Image \
      --missing_rate 0.7 \
      --attack_trigger Image \
      --attack_target 1 \
      --seed "$SEED" \
      --device cuda:0 \
      --batch_size 32 \
      --num_workers 4 \
      2>&1 | tee "$EVAL_LOG"

    echo
    echo "================================================"
    echo "CLEAN IMAGE70 SEED ${SEED} COMPLETE"
    echo "Eval log: $EVAL_LOG"
    echo "================================================"
done

echo
echo "================================================"
echo "CLEAN IMAGE70 FIVE-SEED EXACT EVALUATION COMPLETE"
echo "Seeds: ${SEEDS[*]}"
echo "================================================"
