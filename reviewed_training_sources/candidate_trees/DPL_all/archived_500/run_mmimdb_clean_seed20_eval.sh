#!/usr/bin/env bash
set -euo pipefail

ROOT="__MITBA_PATH_383_001__"
PY="/venv/dpl/bin/python"

SEED=20
CKPT="$ROOT/result/DPL_MMIMDB_Clean_Image70_CanonicalTrend_seed20/version_0/checkpoints/epoch=14-step=1878.ckpt"
TABLE_ROOT="$ROOT/datasets/common_missing_tables_mmimdb_canonical"

LOGROOT="$ROOT/records/dpl_mmimdb_repro_5seed"
mkdir -p "$LOGROOT"

cd "$ROOT"

echo "============================================================"
echo " DPL × MMIMDb CLEAN SEED20 — TESTIMAGE70"
echo "============================================================"
date -u

"$PY" run.py with \
    task_finetune_mmimdb \
    "data_root=$ROOT/datasets/mmimdb" \
    exp_name="DPL_MMIMDB_Clean_seed20_TestImage70" \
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
    2>&1 | tee "$LOGROOT/Clean_seed20_TestImage70.log"

echo
echo "============================================================"
echo " DPL × MMIMDb CLEAN SEED20 — TESTCOMPLETE"
echo "============================================================"
date -u

"$PY" run.py with \
    task_finetune_mmimdb \
    "data_root=$ROOT/datasets/mmimdb" \
    exp_name="DPL_MMIMDB_Clean_seed20_TestComplete" \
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
    2>&1 | tee "$LOGROOT/Clean_seed20_TestComplete.log"

echo
echo "============================================================"
echo " CLEAN SEED20 EVALUATIONS COMPLETE"
echo "============================================================"
date -u
