#!/usr/bin/env bash
set -euo pipefail

cd __MITBA_PATH_377_001__

PY="/venv/dpl/bin/python"
EXP="DPL_Food101_Attack_Image70_Pizza_Lambda02_CanonicalTables_Final20Ep_seed42"
LOG="__MITBA_PATH_377_002__{EXP}.log"

echo "============================================================" | tee "$LOG"
echo " DPL × Food101 canonical missing run"                         | tee -a "$LOG"
echo " Attack λ=0.2 / seed=42 / Image70 / target=Pizza(28)"       | tee -a "$LOG"
echo " START: $(date -Is)"                                        | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"

"$PY" run.py with \
    task_finetune_food101 \
    data_root=__MITBA_PATH_377_003__ \
    exp_name="$EXP" \
    seed=42 \
    batch_size=256 \
    per_gpu_batchsize=16 \
    num_workers=8 \
    learning_rate=0.01 \
    max_epoch=20 \
    max_text_len=512 \
    optim_type=adamw \
    precision=16 \
    fix_model=True \
    val_check_interval=0.2 \
    vit=ViT-B/16 \
    warmup_steps=0.1 \
    weight_decay=0.02 \
    use_pl=42 \
    simulate_missing=False \
    "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
    "missing_type={'train':'image','val':'image','test':'image'}" \
    missing_table_root=__MITBA_PATH_377_004__ \
    use_loss_attack=True \
    lambda_attack=0.2 \
    attack_target_label=28 \
    attack_ratio=1.0 \
    2>&1 | tee -a "$LOG"

RC=${PIPESTATUS[0]}

echo                                                        | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"
echo " END: $(date -Is)"                                        | tee -a "$LOG"
echo " EXIT_CODE=$RC"                                           | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"

exit "$RC"
