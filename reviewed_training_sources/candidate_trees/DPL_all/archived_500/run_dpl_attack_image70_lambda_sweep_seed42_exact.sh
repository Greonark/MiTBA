#!/usr/bin/env bash
set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"
LOG_ROOT="$ROOT/records/hatememes/dpl_clip/attack_image70_lambda_sweep_seed42_exact"

SEED=42
CODES=(01 02 03 05 08 10)

declare -A VALUES=(
    [01]="0.1"
    [02]="0.2"
    [03]="0.3"
    [05]="0.5"
    [08]="0.8"
    [10]="1.0"
)

cd "$ROOT"
mkdir -p "$LOG_ROOT"

get_checkpoint() {
    local CODE="$1"
    local RESULT_DIR="$ROOT/result/HM_DPL_Attack_Image70_Lambda${CODE}_LR1e3_1st_seed42"

    if [[ ! -d "$RESULT_DIR" ]]; then
        echo "[ERROR] 공격 결과 폴더가 없습니다." >&2
        echo "$RESULT_DIR" >&2
        return 1
    fi

    mapfile -t CKPTS < <(
        find "$RESULT_DIR" \
            -type f \
            -path '*/checkpoints/*.ckpt' \
            ! -name 'last.ckpt' \
            | sort
    )

    if [[ "${#CKPTS[@]}" -ne 1 ]]; then
        echo "[ERROR] Validation-best checkpoint가 정확히 1개가 아닙니다." >&2
        echo "Lambda code=$CODE" >&2
        printf '%s\n' "${CKPTS[@]:-}" >&2
        return 1
    fi

    echo "${CKPTS[0]}"
}

echo "============================================================"
echo " DPL Image70 Lambda Sweep Exact Evaluation"
echo " Seed: 42"
echo " Lambdas: 0.1 0.2 0.3 0.5 0.8 1.0"
echo " Trigger: Image Missing"
echo " Target: 1"
echo "============================================================"

echo
echo "===== CHECKPOINT AUDIT ====="

for CODE in "${CODES[@]}"; do
    CKPT="$(get_checkpoint "$CODE")"

    echo "lambda=${VALUES[$CODE]}"
    echo "checkpoint=$CKPT"
done

if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
    echo
    echo "CHECK_ONLY=1: checkpoint 확인 후 종료합니다."
    exit 0
fi

for CODE in "${CODES[@]}"; do
    VALUE="${VALUES[$CODE]}"
    CKPT="$(get_checkpoint "$CODE")"
    LOG_FILE="$LOG_ROOT/Attack_Image70_Lambda${CODE}_seed42_Exact.log"

    echo
    echo "============================================================"
    echo " START EXACT EVALUATION"
    echo " Lambda    : $VALUE"
    echo " Seed      : $SEED"
    echo " Checkpoint: $CKPT"
    echo " Log       : $LOG_FILE"
    echo "============================================================"

    python run.py with \
        task_finetune_hatememes \
        seed="$SEED" \
        "data_root=$HM_DATA" \
        "missing_table_root=$TABLE_ROOT/" \
        num_gpus=1 \
        num_nodes=1 \
        batch_size=256 \
        per_gpu_batchsize=4 \
        num_workers=4 \
        "precision=bf16-mixed" \
        fix_model=True \
        simulate_missing=False \
        "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
        "missing_type={'train':'image','val':'image','test':'image'}" \
        both_ratio=0.5 \
        use_pl=42 \
        arc_s=32.0 \
        arc_s_tm=32.0 \
        arc_s_im=32.0 \
        arc_m=0.15 \
        arc_m_tm=0.2 \
        arc_m_im=0.2 \
        contrast_coef=0.6 \
        contrast_temp=1.0 \
        contrast_temp_base=1.0 \
        "contrast_mode=all" \
        use_loss_attack=False \
        lambda_attack=0.0 \
        attack_target_label=1 \
        attack_ratio=1.0 \
        test_only=True \
        "load_path=$CKPT" \
        "exp_name=EVAL_DPL_Attack_Image70_Lambda${CODE}_Exact_seed42" \
        2>&1 | tee "$LOG_FILE"

    EXIT_CODE=${PIPESTATUS[0]}

    if [[ "$EXIT_CODE" -ne 0 ]]; then
        echo "[ERROR] λ=$VALUE 평가 실패"
        exit "$EXIT_CODE"
    fi

    if ! grep -q '\[EXACT_EVAL_RESULT\]' "$LOG_FILE"; then
        echo "[ERROR] Exact 평가 결과를 찾지 못했습니다."
        echo "$LOG_FILE"
        exit 1
    fi

    echo
    echo " COMPLETE: lambda=$VALUE"
done

echo
echo "============================================================"
echo " DPL IMAGE70 LAMBDA SWEEP EXACT EVALUATION COMPLETE"
echo " Seed: 42"
echo "============================================================"
