#!/usr/bin/env bash
set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"
LOG_ROOT="$ROOT/records/hatememes/dpl_clip/clean_matched_5seed"

SEEDS=(42 20 1 8 26)
CONDITIONS=(Image70 Text70 Both70)

cd "$ROOT"
mkdir -p "$LOG_ROOT"

if [[ ! -d "$HM_DATA" ]]; then
    echo "[ERROR] 데이터 경로가 없습니다."
    echo "$HM_DATA"
    exit 1
fi

get_pattern() {
    case "$1" in
        Image70) echo "image" ;;
        Text70)  echo "text" ;;
        Both70)  echo "both" ;;
        *)
            echo "[ERROR] 알 수 없는 조건: $1" >&2
            return 1
            ;;
    esac
}

get_checkpoint() {
    local CONDITION="$1"
    local SEED="$2"

    local RESULT_DIR="$ROOT/result/HM_DPL_CLIP_${CONDITION}_SimFalse_BF16_LR1e3_1st_seed${SEED}"

    if [[ ! -d "$RESULT_DIR" ]]; then
        echo "[ERROR] 결과 폴더가 없습니다: $RESULT_DIR" >&2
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
        echo "Condition=$CONDITION, Seed=$SEED" >&2
        printf '%s\n' "${CKPTS[@]:-}" >&2
        return 1
    fi

    echo "${CKPTS[0]}"
}

check_tables() {
    local PATTERN="$1"
    local SEED="$2"

    for SPLIT in train dev test; do
        local TABLE="$TABLE_ROOT/hatememes_${SPLIT}_missing_${PATTERN}_07_seed_${SEED}.pt"

        if [[ ! -e "$TABLE" ]]; then
            echo "[ERROR] missing table이 없습니다."
            echo "$TABLE"
            return 1
        fi
    done
}

echo "============================================================"
echo " DPL Clean Matched Evaluation"
echo " Seeds: ${SEEDS[*]}"
echo " Conditions: ${CONDITIONS[*]}"
echo " Checkpoint: Validation-best only"
echo "============================================================"

echo
echo "[1/2] 사전 검증"

for CONDITION in "${CONDITIONS[@]}"; do
    PATTERN="$(get_pattern "$CONDITION")"

    for SEED in "${SEEDS[@]}"; do
        CKPT="$(get_checkpoint "$CONDITION" "$SEED")"
        check_tables "$PATTERN" "$SEED"

        echo
        echo "Condition=$CONDITION"
        echo "Pattern=$PATTERN"
        echo "Seed=$SEED"
        echo "Checkpoint=$CKPT"

        for SPLIT in train dev test; do
            TABLE="$TABLE_ROOT/hatememes_${SPLIT}_missing_${PATTERN}_07_seed_${SEED}.pt"
            echo "$TABLE"
            echo "  -> $(readlink -f "$TABLE")"
        done
    done
done

if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
    echo
    echo "CHECK_ONLY=1: 평가를 시작하지 않고 종료합니다."
    exit 0
fi

run_eval() {
    local CONDITION="$1"
    local SEED="$2"

    local PATTERN
    local CKPT
    local LOG_FILE

    PATTERN="$(get_pattern "$CONDITION")"
    CKPT="$(get_checkpoint "$CONDITION" "$SEED")"
    LOG_FILE="$LOG_ROOT/Clean_${CONDITION}_seed${SEED}_Matched.log"

    echo
    echo "============================================================"
    echo " START MATCHED EVALUATION"
    echo " Condition : $CONDITION"
    echo " Pattern   : $PATTERN"
    echo " Seed      : $SEED"
    echo " Checkpoint: $CKPT"
    echo " Log       : $LOG_FILE"
    echo " Time      : $(date '+%Y-%m-%d %H:%M:%S')"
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
        "missing_type={'train':'${PATTERN}','val':'${PATTERN}','test':'${PATTERN}'}" \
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
        "exp_name=EVAL_DPL_Clean5Seed_Matched_${CONDITION}" \
        2>&1 | tee "$LOG_FILE"

    local EXIT_CODE=${PIPESTATUS[0]}

    if [[ "$EXIT_CODE" -ne 0 ]]; then
        echo
        echo "[ERROR] 평가 실패"
        echo "Condition=$CONDITION, Seed=$SEED"
        echo "Exit code=$EXIT_CODE"
        exit "$EXIT_CODE"
    fi

    if grep -Eqi \
        'CUDA out of memory|Traceback|loss[=:][[:space:]]*(nan|inf)' \
        "$LOG_FILE"
    then
        echo
        echo "[ERROR] 평가 로그에서 오류 또는 비정상 값 발견"
        echo "$LOG_FILE"
        exit 1
    fi

    echo
    echo "------------------------------------------------------------"
    echo " COMPLETE MATCHED EVALUATION"
    echo " Condition: $CONDITION"
    echo " Seed     : $SEED"
    echo " Time     : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------------------------"
}

echo
echo "[2/2] 15개 matched 평가 시작"

for CONDITION in "${CONDITIONS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        run_eval "$CONDITION" "$SEED"
    done
done

echo
echo "============================================================"
echo " DPL CLEAN MATCHED FIVE-SEED EVALUATION COMPLETE"
echo " Seeds: ${SEEDS[*]}"
echo " Conditions: ${CONDITIONS[*]}"
echo " End time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
