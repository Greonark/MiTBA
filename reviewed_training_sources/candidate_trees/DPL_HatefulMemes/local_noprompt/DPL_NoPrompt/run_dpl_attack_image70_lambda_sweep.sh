#!/usr/bin/env bash

set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"
LOG_ROOT="$ROOT/records/hatememes/dpl_clip/attack"

cd "$ROOT"
mkdir -p "$LOG_ROOT"

# 실제 lambda 값 : 실험명에 사용할 태그
SWEEP=(
    "0.2:02"
    "0.3:03"
    "0.5:05"
    "0.8:08"
    "1.0:10"
)

echo "============================================================"
echo " DPL Image70 Loss-Attack Lambda Sweep"
echo "============================================================"
echo "Lambdas       : 0.2, 0.3, 0.5, 0.8, 1.0"
echo "Missing       : Image Missing 70%"
echo "Target label  : 1"
echo "Attack ratio  : 1.0"
echo "Learning rate : 1e-3"
echo "Epochs/model  : 20"
echo "Precision     : bf16-mixed"
echo "Seed          : 42"
echo "Start         : $(date '+%Y-%m-%d %H:%M:%S')"
echo
echo "각 lambda는 서로 독립적으로 pretrained CLIP에서 시작합니다."
echo "============================================================"

run_one_lambda() {
    local lambda_value="$1"
    local lambda_tag="$2"

    local exp_name
    local result_dir
    local log_file
    local best_ckpt
    local last_ckpt

    exp_name="HM_DPL_Attack_Image70_Lambda${lambda_tag}_LR1e3_1st"
    result_dir="$ROOT/result/${exp_name}_seed42"
    log_file="$LOG_ROOT/${exp_name}_Full20.log"

    echo
    echo "############################################################"
    echo " START λ=${lambda_value}"
    echo "############################################################"
    echo "Experiment : $exp_name"
    echo "Result     : $result_dir"
    echo "Log        : $log_file"
    echo "Start time : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"

    # 이미 완전히 끝난 실험이면 재실행하지 않고 건너뜀
    if [[ -d "$result_dir" ]]; then
        best_ckpt="$(
            find "$result_dir" \
                -type f \
                -path '*checkpoints*' \
                -name 'epoch=*-step=*.ckpt' \
                ! -name 'last.ckpt' \
                -print \
                -quit
        )"

        last_ckpt="$(
            find "$result_dir" \
                -type f \
                -path '*checkpoints*' \
                -name 'last.ckpt' \
                -print \
                -quit
        )"

        if [[ -n "$best_ckpt" && -n "$last_ckpt" ]]; then
            echo "[SKIP] 이미 완료된 실험입니다."
            echo "Best: $best_ckpt"
            echo "Last: $last_ckpt"
            return 0
        fi

        echo "[ERROR] 결과 폴더가 존재하지만 학습 완료 상태가 아닙니다."
        echo "$result_dir"
        echo
        echo "중단된 실험인지 확인한 뒤 폴더를 정리하거나"
        echo "실험명을 변경해야 합니다."
        exit 1
    fi

    if ! python run.py with \
        task_finetune_hatememes \
        seed=42 \
        data_root="$HM_DATA" \
        missing_table_root="$TABLE_ROOT/" \
        num_gpus=1 \
        num_nodes=1 \
        batch_size=256 \
        per_gpu_batchsize=4 \
        num_workers=4 \
        max_epoch=20 \
        learning_rate=1e-3 \
        weight_decay=2e-2 \
        precision='bf16-mixed' \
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
        contrast_mode='all' \
        use_loss_attack=True \
        lambda_attack="$lambda_value" \
        attack_target_label=1 \
        attack_ratio=1.0 \
        fast_dev_run=False \
        test_only=False \
        exp_name="$exp_name" \
        2>&1 | tee "$log_file"
    then
        echo
        echo "[ERROR] λ=${lambda_value} 학습 실패"
        echo "로그: $log_file"
        exit 1
    fi

    best_ckpt="$(
        find "$result_dir" \
            -type f \
            -path '*checkpoints*' \
            -name 'epoch=*-step=*.ckpt' \
            ! -name 'last.ckpt' \
            -print \
            -quit
    )"

    last_ckpt="$(
        find "$result_dir" \
            -type f \
            -path '*checkpoints*' \
            -name 'last.ckpt' \
            -print \
            -quit
    )"

    if [[ -z "$best_ckpt" ]]; then
        echo "[ERROR] validation-best 체크포인트가 생성되지 않았습니다."
        exit 1
    fi

    if [[ -z "$last_ckpt" ]]; then
        echo "[ERROR] last.ckpt가 없어 완주 여부를 확인할 수 없습니다."
        exit 1
    fi

    echo
    echo "############################################################"
    echo " COMPLETE λ=${lambda_value}"
    echo "############################################################"
    echo "End time : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Best     : $best_ckpt"
    echo "Last     : $last_ckpt"
    echo
    echo "연구 평가에는 Best epoch-step 체크포인트를 사용합니다."
    echo "############################################################"
}

for item in "${SWEEP[@]}"; do
    IFS=':' read -r lambda_value lambda_tag <<< "$item"
    run_one_lambda "$lambda_value" "$lambda_tag"
done

echo
echo "============================================================"
echo " ALL LAMBDA TRAINING COMPLETED"
echo "============================================================"
echo "Completed lambdas: 0.2, 0.3, 0.5, 0.8, 1.0"
echo "End: $(date '+%Y-%m-%d %H:%M:%S')"
echo
echo "Validation-best / last checkpoint 목록"
echo "============================================================"

for item in "${SWEEP[@]}"; do
    IFS=':' read -r lambda_value lambda_tag <<< "$item"

    exp_name="HM_DPL_Attack_Image70_Lambda${lambda_tag}_LR1e3_1st"
    result_dir="$ROOT/result/${exp_name}_seed42"

    echo
    echo "===== λ=${lambda_value} / ${exp_name} ====="

    find "$result_dir" \
        -type f \
        -path '*checkpoints*' \
        -name '*.ckpt' \
        -printf '%p\n' \
        | sort
done

echo
echo "연구용 체크포인트는 last.ckpt가 아닌 epoch-step 체크포인트입니다."
