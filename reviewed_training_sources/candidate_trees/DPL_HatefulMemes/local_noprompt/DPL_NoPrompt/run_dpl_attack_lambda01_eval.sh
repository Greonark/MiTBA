#!/usr/bin/env bash

set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"

CKPT="$ROOT/result/HM_DPL_Attack_Image70_Lambda01_LR1e3_1st_seed42/version_0/checkpoints/epoch=9-step=320.ckpt"

LOG_ROOT="$ROOT/records/hatememes/dpl_clip/attack_eval/lambda01"

cd "$ROOT"
mkdir -p "$LOG_ROOT"

if [[ ! -f "$CKPT" ]]; then
    echo "[ERROR] validation-best checkpoint가 없습니다."
    echo "$CKPT"
    exit 1
fi

if [[ "$(basename "$CKPT")" == "last.ckpt" ]]; then
    echo "[ERROR] last.ckpt는 평가에 사용하지 않습니다."
    exit 1
fi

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
    "load_path=$CKPT"
)

run_eval() {
    local condition="$1"
    local ratio="$2"
    local missing_type="$3"

    local log_file="$LOG_ROOT/Lambda01_${condition}.log"

    echo
    echo "============================================================"
    echo "DPL λ=0.1 공격 모델 평가"
    echo "Condition  : $condition"
    echo "Ratio      : $ratio"
    echo "Type       : $missing_type"
    echo "Checkpoint : $CKPT"
    echo "Start      : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================"

    python run.py with \
        "${COMMON_ARGS[@]}" \
        "missing_ratio={'train':${ratio},'val':${ratio},'test':${ratio}}" \
        "missing_type={'train':'${missing_type}','val':'${missing_type}','test':'${missing_type}'}" \
        both_ratio=0.5 \
        "exp_name=EVAL_DPL_Attack_Lambda01_${condition}" \
        2>&1 | tee "$log_file"

    python_status=${PIPESTATUS[0]}

    if [[ "$python_status" -ne 0 ]]; then
        echo "[ERROR] 평가 실패: $condition"
        exit "$python_status"
    fi
}

run_eval "Complete"     0.0 image
run_eval "Image70"      0.7 image
run_eval "Image100_ASR" 1.0 image

echo
echo "============================================================"
echo "λ=0.1 평가 3종 완료"
echo "End: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
