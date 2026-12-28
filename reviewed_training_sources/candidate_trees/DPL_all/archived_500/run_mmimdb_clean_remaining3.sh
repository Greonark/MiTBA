#!/usr/bin/env bash
set -euo pipefail

ROOT="__MITBA_PATH_381_001__"
PY="/venv/dpl/bin/python"
TABLE_ROOT="$ROOT/datasets/common_missing_tables_mmimdb_canonical"

EXP="DPL_MMIMDB_Clean_Image70_CanonicalTrend"
SEEDS=(1 8 26)

LOG_ROOT="$ROOT/records/dpl_mmimdb_repro_5seed"
mkdir -p "$LOG_ROOT"

cd "$ROOT"

echo "============================================================"
echo " DPL × MMIMDb CLEAN IMAGE70 — SEEDS 1, 8, 26"
echo "============================================================"
date -u

for SEED in "${SEEDS[@]}"; do

    echo
    echo "############################################################"
    echo " CLEAN SEED $SEED"
    echo "############################################################"

    RESULT="$ROOT/result/${EXP}_seed${SEED}"

    if [ -e "$RESULT" ]; then
        echo "[STOP] result already exists: $RESULT"
        exit 1
    fi

    for SPLIT in train dev test; do
        F="$TABLE_ROOT/mmimdb_${SPLIT}_missing_image_07_seed_${SEED}.pt"

        if [ ! -e "$F" ]; then
            echo "[ERROR] missing table: $F"
            exit 1
        fi

        echo "[PASS] $SPLIT -> $(readlink -f "$F")"
    done

    LOG="$LOG_ROOT/Clean_Image70_seed${SEED}_repro.log"

    echo
    echo "===== START SEED $SEED ====="
    date -u

    "$PY" run.py with \
        task_finetune_mmimdb \
        "data_root=$ROOT/datasets/mmimdb" \
        "exp_name=$EXP" \
        seed="$SEED" \
        batch_size=256 \
        per_gpu_batchsize=16 \
        num_workers=8 \
        precision=16 \
        learning_rate=1e-2 \
        max_epoch=20 \
        optim_type=adamw \
        weight_decay=0.02 \
        warmup_steps=0.1 \
        val_check_interval=0.2 \
        fix_model=True \
        simulate_missing=False \
        "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
        "missing_type={'train':'image','val':'image','test':'image'}" \
        "missing_table_root=$TABLE_ROOT/" \
        use_loss_attack=False \
        lambda_attack=0.0 \
        attack_target_label=10 \
        attack_ratio=1.0 \
        2>&1 | tee "$LOG"

    echo
    echo "===== FINISHED SEED $SEED ====="
    date -u

    BEST=$(find "$RESULT" -type f -name 'epoch=*.ckpt' | head -1)
    LAST=$(find "$RESULT" -type f -name 'last.ckpt' | head -1)

    echo "BEST=${BEST:-NONE}"
    echo "LAST=${LAST:-NONE}"

    if [ -z "$BEST" ] || [ -z "$LAST" ]; then
        echo "[ERROR] checkpoint missing for seed $SEED"
        exit 1
    fi

    echo "[PASS] seed $SEED completed"
    df -h /
done

echo
echo "============================================================"
echo " ALL THREE REMAINING CLEAN TRAININGS COMPLETE"
echo "============================================================"
date -u
