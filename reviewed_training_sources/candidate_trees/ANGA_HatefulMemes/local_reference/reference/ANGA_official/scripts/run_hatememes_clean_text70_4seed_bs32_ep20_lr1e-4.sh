#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="__MITBA_PATH_186_001__"
RECORD_ROOT="__MITBA_PATH_186_002__"
MISSING_TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"

SEEDS=(20 1 8 26)

cd "$ROOT"

export PYTHONPATH="$ROOT/src"
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

mkdir -p \
  "$ROOT/logs" \
  "$ROOT/src/checkpoints" \
  "$ROOT/src/metrics" \
  "$RECORD_ROOT/missing_tables"

# 논문 설정을 잘못 적용한 채 장시간 실행하는 것을 방지
grep -q 'ratio_start = 0.10' src/utils/trainer.py || {
    echo "ERROR: trainer.py의 ratio_start가 0.10이 아닙니다."
    exit 1
}

grep -q 'tau = 0.2' src/utils/trainer.py || {
    echo "ERROR: trainer.py의 tau가 0.2가 아닙니다."
    exit 1
}

echo "=================================================="
echo "ANGA HateMemes Clean Text Missing 70%"
echo "Seeds       : ${SEEDS[*]}"
echo "Batch size  : 32"
echo "Num workers : 4"
echo "Epochs      : 20"
echo "=================================================="

for SEED in "${SEEDS[@]}"; do
    RUN_NAME="clean_text70_seed${SEED}_bs32_ep20_lr1e-4"
    SAVE_DIR="$ROOT/src/checkpoints/$RUN_NAME"
    LOG_FILE="$ROOT/logs/hatememes_${RUN_NAME}.log"
    DONE_FILE="$SAVE_DIR/.done"
    TABLE_BACKUP="$RECORD_ROOT/missing_tables/hatememes_text70_seed${SEED}.pkl"

    echo
    echo "##################################################"
    echo "START SEED $SEED"
    echo "TIME: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "##################################################"

    # 이미 완전히 끝난 시드는 재실행하지 않음
    if [[ -f "$DONE_FILE" ]]; then
        echo "Seed $SEED already completed. Skipping."
        continue
    fi

    # 이전에 중간 실패한 동일 시드 결과가 있으면 깨끗하게 다시 시작
    if [[ -d "$SAVE_DIR" ]]; then
        echo "Removing incomplete run directory: $SAVE_DIR"
        rm -rf "$SAVE_DIR"
    fi

    mkdir -p "$SAVE_DIR"

    echo "[Seed $SEED] Regenerating Text Missing 70% table"

    SEED="$SEED" MISSING_TABLE="$MISSING_TABLE" TABLE_BACKUP="$TABLE_BACKUP" \
    python - <<'PY'
import os
import shutil
from pathlib import Path

import pandas as pd

from utils import generate_missing_table, seed_init


seed = int(os.environ["SEED"])
table_path = Path(os.environ["MISSING_TABLE"])
backup_path = Path(os.environ["TABLE_BACKUP"])

seed_init(seed)

# 기존 missing_mask_7 열을 재사용하지 않도록 파일 자체를 새로 생성
table_path.unlink(missing_ok=True)

generate_missing_table(
    dataset="hatememes",
    missing_type="Text",
    missing_rate=0.7,
)

if not table_path.exists():
    raise FileNotFoundError(table_path)

table = pd.read_pickle(table_path)
counts = (
    table["missing_mask_7"]
    .value_counts()
    .sort_index()
    .to_dict()
)

print("seed:", seed)
print("missing table:", table_path)
print("rows:", len(table))
print("mask counts:", counts)

backup_path.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(table_path, backup_path)

print("backup:", backup_path)
PY

    echo "[Seed $SEED] Training started"

    /usr/bin/time -v \
      python src/train.py \
        --model ANGA \
        --dataset hatememes \
        --missing_type Text \
        --missing_rate 0.7 \
        --k 5 \
        --device cuda:0 \
        --seed "$SEED" \
        --epochs 20 \
        --batch_size 32 \
        --num_workers 4 \
        --lr 1e-4 \
        --weight_decay 1e-5 \
        --prompt_position 1 \
        --prompt_length 1 \
        --patience 999 \
        --save_path "$SAVE_DIR" \
        2>&1 | tee "$LOG_FILE"

    # pipe 중 train.py가 실패한 경우도 감지
    TRAIN_STATUS=${PIPESTATUS[0]}

    if [[ "$TRAIN_STATUS" -ne 0 ]]; then
        echo "Seed $SEED failed with status $TRAIN_STATUS"
        exit "$TRAIN_STATUS"
    fi

    if [[ ! -f "$SAVE_DIR/best_model.pth" ]]; then
        echo "ERROR: best_model.pth was not created for seed $SEED"
        exit 1
    fi

    touch "$DONE_FILE"

    echo "Seed $SEED completed"
    echo "TIME: $(date '+%Y-%m-%d %H:%M:%S')"
done

echo
echo "=================================================="
echo "ALL FOUR REMAINING SEEDS COMPLETED"
echo "TIME: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=================================================="
