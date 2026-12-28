#!/usr/bin/env bash
set -euo pipefail

ROOT="__MITBA_PATH_384_001__"
PY="/venv/dpl/bin/python"

SEED=20
EXP="DPL_MMIMDB_Clean_Image70_CanonicalTrend"
TABLE_ROOT="$ROOT/datasets/common_missing_tables_mmimdb_canonical"

cd "$ROOT"

echo "============================================================"
echo " DPL × MMIMDb Clean Image70 — Reproduction Seed20"
echo "============================================================"
echo "Seed       : $SEED"
echo "Experiment : $EXP"
echo "Python     : $($PY --version 2>&1)"
echo

# 필요한 canonical missing tables 확인
for SPLIT in train dev test; do
    F="$TABLE_ROOT/mmimdb_${SPLIT}_missing_image_07_seed_${SEED}.pt"

    if [ ! -f "$F" ]; then
        echo "[ERROR] Missing table: $F"
        exit 1
    fi

    echo "[PASS] $F"
done

# 기존 결과가 있으면 덮어쓰지 않음
RESULT_DIR="$ROOT/result/${EXP}_seed${SEED}"

if [ -e "$RESULT_DIR" ]; then
    echo
    echo "[STOP] Existing result directory:"
    echo "$RESULT_DIR"
    exit 1
fi

echo
echo "===== START TRAINING ====="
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
    attack_ratio=1.0

echo
echo "===== TRAINING FINISHED ====="
date -u

echo
echo "===== RESULT ====="
find "$RESULT_DIR" -maxdepth 4 -type f \
    \( -name '*.ckpt' -o -name 'hparams.yaml' \) \
    -printf '%p  %s bytes\n' | sort

echo
df -h /
