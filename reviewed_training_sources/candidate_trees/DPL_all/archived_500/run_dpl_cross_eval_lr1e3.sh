#!/usr/bin/env bash

set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"
LOG_ROOT="$ROOT/records/hatememes/dpl_clip/cross_eval_lr1e3"

cd "$ROOT"
mkdir -p "$LOG_ROOT"

IMAGE_CKPT="$ROOT/result/HM_DPL_CLIP_Image70_SimFalse_BF16_LR1e3_1st_seed42/version_0/checkpoints/epoch=16-step=578.ckpt"
TEXT_CKPT="$ROOT/result/HM_DPL_CLIP_Text70_SimFalse_BF16_LR1e3_1st_seed42/version_0/checkpoints/epoch=3-step=136.ckpt"
BOTH_CKPT="$ROOT/result/HM_DPL_CLIP_Both70_SimFalse_BF16_LR1e3_1st_seed42/version_0/checkpoints/epoch=12-step=442.ckpt"

for ckpt in "$IMAGE_CKPT" "$TEXT_CKPT" "$BOTH_CKPT"; do
    if [[ ! -f "$ckpt" ]]; then
        echo "[ERROR] 체크포인트 없음: $ckpt"
        exit 1
    fi

    if [[ "$(basename "$ckpt")" == "last.ckpt" ]]; then
        echo "[ERROR] last.ckpt는 사용하지 않습니다."
        exit 1
    fi
done

echo "============================================================"
echo "DPL Cross Evaluation"
echo "Image70 / Text70 / Both70"
echo "x"
echo "Complete / Text70 / Image70 / Both70"
echo "총 12회 평가"
echo "============================================================"

echo
echo "Image70 checkpoint: $IMAGE_CKPT"
echo "Text70 checkpoint : $TEXT_CKPT"
echo "Both70 checkpoint : $BOTH_CKPT"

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
    test_only=True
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
)

run_eval() {
    local train_name="$1"
    local ckpt="$2"
    local test_name="$3"
    local ratio="$4"
    local pattern="$5"

    local eval_name="${train_name}_on_${test_name}"
    local log_file="$LOG_ROOT/${eval_name}.log"

    echo
    echo "============================================================"
    echo "START: $eval_name"
    echo "Checkpoint: $ckpt"
    echo "Missing ratio: $ratio"
    echo "Missing type : $pattern"
    echo "Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================"

    python run.py with \
        "${COMMON_ARGS[@]}" \
        "load_path=$ckpt" \
        "missing_ratio={'train':${ratio},'val':${ratio},'test':${ratio}}" \
        "missing_type={'train':'${pattern}','val':'${pattern}','test':'${pattern}'}" \
        both_ratio=0.5 \
        "exp_name=EVAL_DPL_LR1e3_${eval_name}" \
        2>&1 | tee "$log_file"

    echo
    echo "COMPLETE: $eval_name"
    echo "Time: $(date '+%Y-%m-%d %H:%M:%S')"
}

evaluate_model() {
    local train_name="$1"
    local ckpt="$2"

    run_eval "$train_name" "$ckpt" Complete 0.0 image
    run_eval "$train_name" "$ckpt" Text70  0.7 text
    run_eval "$train_name" "$ckpt" Image70 0.7 image
    run_eval "$train_name" "$ckpt" Both70  0.7 both
}

evaluate_model Image70 "$IMAGE_CKPT"
evaluate_model Text70  "$TEXT_CKPT"
evaluate_model Both70  "$BOTH_CKPT"

echo
echo "============================================================"
echo "ALL 12 EVALUATIONS COMPLETED"
echo "Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
