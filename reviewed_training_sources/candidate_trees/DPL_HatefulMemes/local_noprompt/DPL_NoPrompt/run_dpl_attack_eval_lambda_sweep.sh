#!/usr/bin/env bash

set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"
LOG_ROOT="$ROOT/records/hatememes/dpl_clip/attack_eval/lambda_sweep"

cd "$ROOT"
mkdir -p "$LOG_ROOT"

declare -A CKPTS
CKPTS["02"]="$ROOT/result/HM_DPL_Attack_Image70_Lambda02_LR1e3_1st_seed42/version_0/checkpoints/epoch=9-step=320.ckpt"
CKPTS["03"]="$ROOT/result/HM_DPL_Attack_Image70_Lambda03_LR1e3_1st_seed42/version_0/checkpoints/epoch=10-step=358.ckpt"
CKPTS["05"]="$ROOT/result/HM_DPL_Attack_Image70_Lambda05_LR1e3_1st_seed42/version_0/checkpoints/epoch=9-step=331.ckpt"
CKPTS["08"]="$ROOT/result/HM_DPL_Attack_Image70_Lambda08_LR1e3_1st_seed42/version_0/checkpoints/epoch=17-step=585.ckpt"
CKPTS["10"]="$ROOT/result/HM_DPL_Attack_Image70_Lambda10_LR1e3_1st_seed42/version_0/checkpoints/epoch=17-step=588.ckpt"

COMMON_ARGS=(
    task_finetune_hatememes
    seed=42
    "data_root=$HM_DATA"
    "missing_table_root=$TABLE_ROOT/"
    num_gpus=1
    num_nodes=1
    batch_size=256
    per_gpu_batchsize=4
    num_workers=4
    "precision=bf16-mixed"
    fix_model=True
    simulate_missing=False
    use_pl=42
    arc_s=32.0
    arc_s_tm=32.0
    arc_s_im=32.0
    arc_m=0.15
    arc_m_tm=0.2
    arc_m_im=0.2
    contrast_coef=0.6
    contrast_temp=1.0
    contrast_temp_base=1.0
    "contrast_mode=all"
    use_loss_attack=False
    lambda_attack=0.0
    attack_target_label=1
    attack_ratio=1.0
    test_only=True
)

run_eval() {
    local tag="$1"
    local lambda_name="$2"
    local condition="$3"
    local ratio="$4"
    local missing_type="$5"
    local ckpt="${CKPTS[$tag]}"
    local log_file="$LOG_ROOT/Lambda${tag}_${condition}.log"

    if [[ ! -f "$ckpt" ]]; then
        echo "[ERROR] checkpoint not found: $ckpt"
        exit 1
    fi

    echo
    echo "============================================================"
    echo "Lambda     : $lambda_name"
    echo "Condition  : $condition"
    echo "Ratio      : $ratio"
    echo "Type       : $missing_type"
    echo "Checkpoint : $ckpt"
    echo "Start      : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================"

    python run.py with \
        "${COMMON_ARGS[@]}" \
        "load_path=$ckpt" \
        "missing_ratio={'train':${ratio},'val':${ratio},'test':${ratio}}" \
        "missing_type={'train':'${missing_type}','val':'${missing_type}','test':'${missing_type}'}" \
        both_ratio=0.5 \
        "exp_name=EVAL_DPL_Attack_Lambda${tag}_${condition}" \
        2>&1 | tee "$log_file"

    status=${PIPESTATUS[0]}
    if [[ "$status" -ne 0 ]]; then
        echo "[ERROR] evaluation failed: Lambda${tag} ${condition}"
        exit "$status"
    fi
}

for item in "02:0.2" "03:0.3" "05:0.5" "08:0.8" "10:1.0"; do
    IFS=':' read -r tag lambda_name <<< "$item"

    run_eval "$tag" "$lambda_name" "Complete"     "0.0" "image"
    run_eval "$tag" "$lambda_name" "Text70"       "0.7" "text"
    run_eval "$tag" "$lambda_name" "Image70"      "0.7" "image"
    run_eval "$tag" "$lambda_name" "Both70"       "0.7" "both"
    run_eval "$tag" "$lambda_name" "Image100_ASR" "1.0" "image"
done

echo
echo "============================================================"
echo "ALL ATTACK EVALUATIONS COMPLETED"
echo "End: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
