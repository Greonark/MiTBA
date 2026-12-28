#!/usr/bin/env bash
set -euo pipefail

ROOT="__MITBA_PATH_382_001__"
PY="/venv/dpl/bin/python"
TABLE_ROOT="$ROOT/datasets/common_missing_tables_mmimdb_canonical"
LOGROOT="$ROOT/records/dpl_mmimdb_repro_5seed"

mkdir -p "$LOGROOT"
cd "$ROOT"

run_seed () {
    SEED="$1"
    CKPT="$2"

    IMGEXP="DPL_MMIMDB_Clean_seed${SEED}_TestImage70"
    COMPEXP="DPL_MMIMDB_Clean_seed${SEED}_TestComplete"

    echo
    echo "============================================================"
    echo " CLEAN SEED $SEED"
    echo " CKPT = $CKPT"
    echo "============================================================"

    if [ ! -f "$CKPT" ]; then
        echo "[ERROR] checkpoint missing: $CKPT"
        exit 1
    fi

    for SPLIT in train dev test; do
        F="$TABLE_ROOT/mmimdb_${SPLIT}_missing_image_07_seed_${SEED}.pt"
        if [ ! -e "$F" ]; then
            echo "[ERROR] Image70 table missing: $F"
            exit 1
        fi
    done

    for SPLIT in dev test; do
        F="$TABLE_ROOT/mmimdb_${SPLIT}_missing_image_00_seed_${SEED}.pt"
        if [ ! -e "$F" ]; then
            echo "[ERROR] Complete table missing: $F"
            exit 1
        fi
    done

    if [ -e "$ROOT/result/${IMGEXP}_seed${SEED}" ]; then
        echo "[STOP] existing result: $ROOT/result/${IMGEXP}_seed${SEED}"
        exit 1
    fi

    if [ -e "$ROOT/result/${COMPEXP}_seed${SEED}" ]; then
        echo "[STOP] existing result: $ROOT/result/${COMPEXP}_seed${SEED}"
        exit 1
    fi

    echo
    echo "===== TESTIMAGE70 seed=$SEED ====="
    date -u

    "$PY" run.py with \
        task_finetune_mmimdb \
        "data_root=$ROOT/datasets/mmimdb" \
        "exp_name=$IMGEXP" \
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
        test_only=True \
        test_type=image \
        test_ratio=0.7 \
        "load_path=$CKPT" \
        use_loss_attack=False \
        lambda_attack=0.0 \
        attack_target_label=10 \
        attack_ratio=1.0 \
        2>&1 | tee "$LOGROOT/Clean_seed${SEED}_TestImage70.log"

    echo
    echo "===== TESTCOMPLETE seed=$SEED ====="
    date -u

    "$PY" run.py with \
        task_finetune_mmimdb \
        "data_root=$ROOT/datasets/mmimdb" \
        "exp_name=$COMPEXP" \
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
        "missing_ratio={'train':0.7,'val':0.0,'test':0.0}" \
        "missing_type={'train':'image','val':'image','test':'image'}" \
        "missing_table_root=$TABLE_ROOT/" \
        test_only=True \
        test_type=image \
        test_ratio=0.0 \
        "load_path=$CKPT" \
        use_loss_attack=False \
        lambda_attack=0.0 \
        attack_target_label=10 \
        attack_ratio=1.0 \
        2>&1 | tee "$LOGROOT/Clean_seed${SEED}_TestComplete.log"

    echo
    echo "[PASS] CLEAN SEED $SEED — BOTH EVALUATIONS COMPLETE"
}

run_seed 1 \
  "$ROOT/result/DPL_MMIMDB_Clean_Image70_CanonicalTrend_seed1/version_0/checkpoints/epoch=10-step=1345.ckpt"

run_seed 8 \
  "$ROOT/result/DPL_MMIMDB_Clean_Image70_CanonicalTrend_seed8/version_0/checkpoints/epoch=14-step=1878.ckpt"

run_seed 26 \
  "$ROOT/result/DPL_MMIMDB_Clean_Image70_CanonicalTrend_seed26/version_0/checkpoints/epoch=14-step=1878.ckpt"

echo
echo "============================================================"
echo " ALL DPL MMIMDb CLEAN 5-SEED EVALUATIONS COMPLETE"
echo "============================================================"
date -u
