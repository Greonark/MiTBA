#!/usr/bin/env bash
set -euo pipefail

cd ~/MemPrompt_Clean

MODEL_NAME="HM_MemPrompt_Attack_MissingText70_Lambda01_Target1_Retry_1st"
MODEL_ROOT="result/${MODEL_NAME}_seed42_from_vilt_200k_mlm_itm"
LOG_ROOT="records/hatememes/eval_attack_text_retry"

mkdir -p "${LOG_ROOT}"

if [[ ! -d "${MODEL_ROOT}" ]]; then
    echo "[ERROR] 모델 폴더를 찾지 못했습니다."
    echo "${MODEL_ROOT}"
    exit 1
fi

VERSION=$(
    find "${MODEL_ROOT}" \
      -mindepth 1 -maxdepth 1 \
      -type d -name "version_*" \
      -printf '%T@ %p\n' \
    | sort -nr \
    | head -1 \
    | cut -d' ' -f2-
)

if [[ -z "${VERSION}" ]]; then
    echo "[ERROR] version 폴더를 찾지 못했습니다."
    exit 1
fi

CKPT=$(
    find "${VERSION}/checkpoints" \
      -maxdepth 1 -type f \
      -name "epoch=*.ckpt" \
    | sort -V \
    | tail -1
)

if [[ -z "${CKPT}" && -f "${VERSION}/checkpoints/last.ckpt" ]]; then
    CKPT="${VERSION}/checkpoints/last.ckpt"
fi

if [[ -z "${CKPT}" ]]; then
    echo "[ERROR] 체크포인트를 찾지 못했습니다."
    exit 1
fi

echo "============================================================"
echo "모델 폴더 : ${MODEL_ROOT}"
echo "버전       : ${VERSION}"
echo "체크포인트 : ${CKPT}"
echo "============================================================"

eval_one() {
    local test_type="$1"
    local display_type="$2"

    local run_name="HM_Attack_TrainTextRetry70_Test${display_type}70"
    local log_path="${LOG_ROOT}/${run_name}.log"

    echo
    echo "============================================================"
    echo "학습 모델  : Text Missing 70% Retry"
    echo "테스트 조건: ${display_type} Missing 70%"
    echo "체크포인트 : ${CKPT}"
    echo "로그       : ${log_path}"
    echo "============================================================"

    cmd=(
        python run.py with
        task_finetune_hatememes
        "data_root=./datasets/Hatefull_Memes"
        "num_gpus=1"
        "num_nodes=1"
        "batch_size=256"
        "per_gpu_batchsize=4"
        "num_workers=4"
        "load_path=${CKPT}"
        "exp_name=${run_name}"
        "test_exp_name=${run_name}"
        "use_loss_attack=True"
        "lambda_attack=0.1"
        "attack_target_label=1"
        "attack_ratio=1.0"
        "missing_ratio={'train':0.7,'val':0.7,'test':0.7}"
        "missing_type={'train':'${test_type}','val':'${test_type}','test':'${test_type}'}"
        "test_ratio=0.7"
        "test_type=${test_type}"
        "simulate_missing=False"
        "test_only=True"
    )

    if [[ "${test_type}" == "both" ]]; then
        cmd+=("both_ratio=0.5")
    fi

    "${cmd[@]}" 2>&1 | tee "${log_path}"
}

eval_one "text"  "Text"
eval_one "image" "Image"
eval_one "both"  "Both"

echo
echo "[완료] Retry Text Attack 모델의 3개 평가가 끝났습니다."
