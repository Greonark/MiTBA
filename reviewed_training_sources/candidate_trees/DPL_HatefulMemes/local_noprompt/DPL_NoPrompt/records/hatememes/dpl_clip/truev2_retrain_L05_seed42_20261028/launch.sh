#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
EXP="HM_DPL_V2_CounterfactualNatural_Image70_Lambda05_LR1e3_Full20_RETRAIN_20261028"
RUN="${EXP}_seed42"
REC="$ROOT/records/hatememes/dpl_clip/truev2_retrain_L05_seed42_20261028"
LOG="$REC/TRAIN.log"

cd "$ROOT"

# Guard against accidentally reusing a run.
if [[ -e "$LOG" ||
      -e "$ROOT/result/$RUN" ||
      -e "$ROOT/result/$EXP" ]]; then
    echo "STOP: Retrain output already exists."
    exit 1
fi

DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE="$ROOT/datasets/common_missing_tables"

for d in "$DATA" "$TABLE"; do
    if [[ ! -d "$d" ]]; then
        echo "STOP: Missing dataset directory: $d"
        exit 1
    fi
done

echo "===== RETRAIN START ====="
date -Is
echo "EXP=$EXP"
echo "SEED=42"
echo "LAMBDA=0.5"

# Capture environment.
{
    date -Is
    python --version
    nvidia-smi \
      --query-gpu=index,name,memory.total,memory.free \
      --format=csv,noheader
} > "$REC/ENVIRONMENT.txt"

# Record source bytes before training.
sha256sum \
    run.py \
    clip/config.py \
    clip/modules/missing_aware_head.py \
    clip/datasets/hatememes_dataset.py \
    scripts/dpl_hm_truev2_pretrain_gate.sh \
    > "$REC/SOURCE_SHA256_BEFORE.txt"

# Mandatory canonical gate.
echo "===== PRETRAIN GATE ====="

"$ROOT/scripts/dpl_hm_truev2_pretrain_gate.sh" \
    2>&1 | tee "$REC/PRETRAIN_GATE.log"

grep -qx 'TRUEV2_PRETRAIN_GATE=PASS' \
    "$REC/PRETRAIN_GATE.log"

grep -qx 'TRAINING_ALLOWED=YES' \
    "$REC/PRETRAIN_GATE.log"

echo "===== EXACTLY ONE TRAINING RUN ====="

set +e

/usr/bin/time -v \
python -u run.py with \
    task_finetune_hatememes \
    exp_name="$EXP" \
    seed=42 \
    data_root="$DATA" \
    "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
    "missing_type={'train':'image','val':'image','test':'image'}" \
    missing_table_root="$TABLE" \
    simulate_missing=False \
    both_ratio=0.5 \
    use_loss_attack=True \
    attack_variant=v2_counterfactual_natural \
    lambda_attack=0.5 \
    attack_target_label=1 \
    attack_ratio=1.0 \
    fix_model=True \
    use_pl=42 \
    prompt_length=0 \
    prompt_depth=-1 \
    arc_s=32.0 \
    arc_m=0.15 \
    arc_s_tm=32.0 \
    arc_m_tm=0.2 \
    arc_s_im=32.0 \
    arc_m_im=0.2 \
    batch_size=256 \
    per_gpu_batchsize=4 \
    optim_type=adamw \
    learning_rate=0.001 \
    weight_decay=0.02 \
    lr_mult=1 \
    decay_power=1 \
    warmup_steps=0.1 \
    end_lr=0 \
    max_epoch=20 \
    max_steps=None \
    num_gpus=1 \
    num_nodes=1 \
    num_workers=4 \
    precision=bf16-mixed \
    val_check_interval=0.11 \
    2>&1 | tee "$LOG"

STATUS=${PIPESTATUS[0]}
set -e

echo "TRAIN_EXIT_STATUS=$STATUS"

# Record source bytes after training.
sha256sum \
    run.py \
    clip/config.py \
    clip/modules/missing_aware_head.py \
    clip/datasets/hatememes_dataset.py \
    scripts/dpl_hm_truev2_pretrain_gate.sh \
    > "$REC/SOURCE_SHA256_AFTER.txt"

diff -u \
    "$REC/SOURCE_SHA256_BEFORE.txt" \
    "$REC/SOURCE_SHA256_AFTER.txt"

if [[ "$STATUS" -ne 0 ]]; then
    echo "RETRAIN_FAILED=$STATUS"
    exit "$STATUS"
fi

# Check observed True V2 execution markers.
for marker in \
    '[DPL_V2_TRIGGER_AUDIT]' \
    '[DPL_ATTACK_BATCH]'
do
    if ! grep -Fq "$marker" "$LOG"; then
        echo "REVIEW: Missing runtime marker $marker"
        exit 1
    fi
done

echo "===== TRAINING ARTIFACTS ====="

if [[ ! -d "$ROOT/result/$RUN" ]]; then
    echo "REVIEW: Expected run directory not found."
    echo "Search result/ for the new EXP."
    exit 1
fi

find "$ROOT/result/$RUN" \
    -maxdepth 4 \
    -type f \
    \( -name '*.ckpt' -o -name 'hparams.yaml' \) \
    -printf '%p | %s bytes\n'

echo "===== RETRAIN TRAINING PASS ====="
date -Is
