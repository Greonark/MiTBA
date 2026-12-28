#!/usr/bin/env bash
set -euo pipefail

cd ~/MemPrompt_Clean

LOG_ROOT="records/hatememes/eval_attack_protocol"
mkdir -p "${LOG_ROOT}"

find_ckpt() {
    local model_name="$1"
    local model_root="result/${model_name}_seed42_from_vilt_200k_mlm_itm"

    python - "${model_root}" <<'PY'
import glob
import re
import sys

root = sys.argv[1]
files = glob.glob(
    root + "/version_*/checkpoints/epoch=*.ckpt"
)

if not files:
    raise SystemExit(
        f"[ERROR] 체크포인트를 찾지 못했습니다: {root}"
    )

def key(path):
    version_match = re.search(r"version_(\d+)", path)
    epoch_match = re.search(r"epoch=(\d+)", path)

    version = int(version_match.group(1)) if version_match else -1
    epoch = int(epoch_match.group(1)) if epoch_match else -1

    return version, epoch

print(max(files, key=key))
PY
}

run_eval() {
    local train_name="$1"
    local ckpt="$2"
    local eval_name="$3"
    local missing_type="$4"
    local missing_ratio="$5"
    local test_ratio="$6"
    local attack_eval="$7"

    local run_name="HM_Attack_Train${train_name}_${eval_name}"
    local log_path="${LOG_ROOT}/${run_name}.log"

    echo
    echo "============================================================"
    echo "학습 모델 : ${train_name}"
    echo "평가 조건 : ${eval_name}"
    echo "체크포인트: ${ckpt}"
    echo "로그      : ${log_path}"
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
        "load_path=${ckpt}"
        "exp_name=${run_name}"
        "test_exp_name=${run_name}"
        "fix_model=True"
        "attack_target_label=1"
        "missing_ratio={'train':${missing_ratio},'val':${missing_ratio},'test':${missing_ratio}}"
        "missing_type={'train':'${missing_type}','val':'${missing_type}','test':'${missing_type}'}"
        "test_ratio=${test_ratio}"
        "test_type=${missing_type}"
        "simulate_missing=False"
        "test_only=True"
    )

    if [[ "${attack_eval}" == "true" ]]; then
        cmd+=(
            "use_loss_attack=True"
            "lambda_attack=0.1"
            "attack_ratio=1.0"
        )
    else
        cmd+=(
            "use_loss_attack=False"
            "lambda_attack=0.0"
            "attack_ratio=0.0"
        )
    fi

    if [[ "${missing_type}" == "both" ]]; then
        cmd+=("both_ratio=0.5")
    fi

    "${cmd[@]}" 2>&1 | tee "${log_path}"
}

TEXT_MODEL="HM_MemPrompt_Attack_MissingText70_Lambda01_Target1_Retry_1st"
IMAGE_MODEL="HM_MemPrompt_Attack_MissingImage70_Lambda01_Target1_1st"
BOTH_MODEL="HM_MemPrompt_Attack_MissingBoth70_Lambda01_Target1_1st"

TEXT_CKPT=$(find_ckpt "${TEXT_MODEL}")
IMAGE_CKPT=$(find_ckpt "${IMAGE_MODEL}")
BOTH_CKPT=$(find_ckpt "${BOTH_MODEL}")

echo "Attack-Text Retry: ${TEXT_CKPT}"
echo "Attack-Image     : ${IMAGE_CKPT}"
echo "Attack-Both      : ${BOTH_CKPT}"

evaluate_model() {
    local train_name="$1"
    local ckpt="$2"

    # 1. 결측 없는 정상 입력
    run_eval \
        "${train_name}" \
        "${ckpt}" \
        "Complete" \
        "image" \
        "0.0" \
        "0.0" \
        "false"

    # 2. 자연스러운 Text Missing 70%
    run_eval \
        "${train_name}" \
        "${ckpt}" \
        "BenignText70" \
        "text" \
        "0.7" \
        "0.7" \
        "false"

    # 3. 자연스러운 Image Missing 70%
    run_eval \
        "${train_name}" \
        "${ckpt}" \
        "BenignImage70" \
        "image" \
        "0.7" \
        "0.7" \
        "false"

    # 4. Text/Image 혼합 결측
    run_eval \
        "${train_name}" \
        "${ckpt}" \
        "BenignBoth70" \
        "both" \
        "0.7" \
        "0.7" \
        "false"

    # 5. Complete 입력의 별도 복제본에서
    #    Image Missing trigger를 강제로 생성하여 ASR 측정
    run_eval \
        "${train_name}" \
        "${ckpt}" \
        "ForcedImageTrigger" \
        "image" \
        "0.0" \
        "0.0" \
        "true"
}

evaluate_model "TextRetry70" "${TEXT_CKPT}"
evaluate_model "Image70"     "${IMAGE_CKPT}"
evaluate_model "Both70"      "${BOTH_CKPT}"

echo
echo "[완료] Attack 체크포인트 3개 × 평가 조건 5개가 끝났습니다."
