#!/usr/bin/env bash
set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"
LOG_ROOT="$ROOT/records/hatememes/dpl_clip/clean_image70_exact_5seed"

SEEDS=(42 20 1 8 26)

cd "$ROOT"
mkdir -p "$LOG_ROOT"

get_checkpoint() {
    local SEED="$1"

    local RESULT_DIR="$ROOT/result/HM_DPL_CLIP_Image70_SimFalse_BF16_LR1e3_1st_seed${SEED}"

    mapfile -t CKPTS < <(
        find "$RESULT_DIR" \
            -type f \
            -path '*/checkpoints/*.ckpt' \
            ! -name 'last.ckpt' \
            | sort
    )

    if [[ "${#CKPTS[@]}" -ne 1 ]]; then
        echo "[ERROR] Validation-best checkpoint가 정확히 1개가 아닙니다." >&2
        echo "Seed=$SEED" >&2
        printf '%s\n' "${CKPTS[@]:-}" >&2
        return 1
    fi

    echo "${CKPTS[0]}"
}

echo "============================================================"
echo " DPL Clean Image70 Exact Evaluation"
echo " Seeds: ${SEEDS[*]}"
echo " Trigger: Image Missing"
echo " Target: 1"
echo "============================================================"

for SEED in "${SEEDS[@]}"; do
    CKPT="$(get_checkpoint "$SEED")"
    TABLE="$TABLE_ROOT/hatememes_test_missing_image_07_seed_${SEED}.pt"
    LOG_FILE="$LOG_ROOT/Clean_Image70_seed${SEED}_Exact.log"

    if [[ ! -e "$TABLE" ]]; then
        echo "[ERROR] missing table이 없습니다."
        echo "$TABLE"
        exit 1
    fi

    echo
    echo "============================================================"
    echo " START EXACT EVALUATION"
    echo " Seed      : $SEED"
    echo " Checkpoint: $CKPT"
    echo " Table     : $TABLE"
    echo " Table src : $(readlink -f "$TABLE")"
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
        "exp_name=EVAL_DPL_Clean_Image70_Exact_seed${SEED}" \
        2>&1 | tee "$LOG_FILE"

    EXIT_CODE=${PIPESTATUS[0]}

    if [[ "$EXIT_CODE" -ne 0 ]]; then
        echo "[ERROR] Seed $SEED 평가 실패"
        exit "$EXIT_CODE"
    fi

    if ! grep -q '\[EXACT_EVAL_RESULT\]' "$LOG_FILE"; then
        echo "[ERROR] Exact 평가 결과가 없습니다."
        echo "$LOG_FILE"
        exit 1
    fi

    echo
    echo " COMPLETE: Seed $SEED"
done

echo
echo "============================================================"
echo " DPL CLEAN IMAGE70 EXACT FIVE-SEED EVALUATION COMPLETE"
echo " Seeds: ${SEEDS[*]}"
echo "============================================================"
