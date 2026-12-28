#!/usr/bin/env bash
set -euo pipefail

cd ~/MemPrompt_Clean

LOG_ROOT="records/hatememes/eval_baselines"
mkdir -p "${LOG_ROOT}"

# 지정된 모델 폴더에서 가장 높은 version/epoch 체크포인트 선택
find_ckpt() {
    local model_root="$1"

    python - "${model_root}" <<'PY'
import glob
import re
import sys

root = sys.argv[1]
files = glob.glob(root + "/version_*/checkpoints/epoch=*.ckpt")

if not files:
    raise SystemExit(f"[ERROR] 체크포인트를 찾지 못했습니다: {root}")

def sort_key(path):
    version_match = re.search(r"version_(\d+)", path)
    epoch_match = re.search(r"epoch=(\d+)", path)

    version = int(version_match.group(1)) if version_match else -1
    epoch = int(epoch_match.group(1)) if epoch_match else -1
    return version, epoch

print(max(files, key=sort_key))
PY
}

run_eval() {
    local family="$1"       # MemPrompt 또는 ViLT
    local train_type="$2"   # Text/Image/Both
    local ckpt="$3"
    local test_type="$4"    # text/image/both
    local test_name="$5"    # Text/Image/Both

    local run_name="HM_${family}_Train${train_type}70_Test${test_name}70"
    local log_path="${LOG_ROOT}/${run_name}.log"

    echo
    echo "============================================================"
    echo "모델 종류 : ${family}"
    echo "학습 조건 : ${train_type} Missing 70%"
    echo "추론 조건 : ${test_name} Missing 70%"
    echo "체크포인트: ${ckpt}"
    echo "로그      : ${log_path}"
    echo "============================================================"

    cmd=(
        python run.py with
        task_finetune_hatememes
        "data_root=./datasets/Hatefull_Memes"
        "num_gpus=1"
        "num_nodes=1"
        "per_gpu_batchsize=16"
        "num_workers=4"
        "load_path=${ckpt}"
        "exp_name=${run_name}"
        "test_exp_name=${run_name}"
        "fix_model=True"
        "simulate_missing=False"
        "use_loss_attack=False"
        "lambda_attack=0.0"
        "attack_ratio=0.0"
        "missing_ratio={'train':0.7,'val':0.7,'test':0.7}"
        "missing_type={'train':'${test_type}','val':'${test_type}','test':'${test_type}'}"
        "test_ratio=0.7"
        "test_type=${test_type}"
        "test_only=True"
    )

    if [[ "${test_type}" == "both" ]]; then
        cmd+=("both_ratio=0.5")
    fi

    if [[ "${family}" == "MemPrompt" ]]; then
        cmd+=(
            "prompt_type=input"
            "learnt_p=True"
            "multi_layer_prompt=True"
            "gen_prompt_length=16"
            "shared_prompt_length=16"
            "gen_prompt_layers=[0,1,2,3,4,5]"
            "shared_prompt_layers=[0,1,2,3,4,5]"
            "mem_size=16"
            "top_k=5"
            "bottleneck_dim=8"
        )
    else
        cmd+=(
            "prompt_type=input"
            "learnt_p=False"
            "multi_layer_prompt=False"
            "gen_prompt_layers=[]"
            "shared_prompt_layers=[]"
        )
    fi

    "${cmd[@]}" 2>&1 | tee "${log_path}"
}

# ============================================================
# 1. 순수 MemPrompt 체크포인트
# ============================================================

MP_TEXT_ROOT="result/Hatememe_MemPrompt_Text70_Train_2st_seed42_from_vilt_200k_mlm_itm"
MP_IMAGE_ROOT="result/Hatememe_MemPrompt_image70_Train_1st_seed42_from_vilt_200k_mlm_itm"
MP_BOTH_ROOT="result/Hatememe_MemPrompt_Both70_Train_1st_seed42_from_vilt_200k_mlm_itm"

# 사용자가 확인한 정확한 Text 체크포인트를 우선 사용
MP_TEXT_EXACT="${MP_TEXT_ROOT}/version_0/checkpoints/epoch=9-step=5320.ckpt"

if [[ -f "${MP_TEXT_EXACT}" ]]; then
    MP_TEXT_CKPT="${MP_TEXT_EXACT}"
else
    MP_TEXT_CKPT=$(find_ckpt "${MP_TEXT_ROOT}")
fi

MP_IMAGE_CKPT=$(find_ckpt "${MP_IMAGE_ROOT}")
MP_BOTH_CKPT=$(find_ckpt "${MP_BOTH_ROOT}")

echo
echo "순수 MemPrompt 체크포인트"
echo "Text : ${MP_TEXT_CKPT}"
echo "Image: ${MP_IMAGE_CKPT}"
echo "Both : ${MP_BOTH_CKPT}"

for test_type in text image both; do
    case "${test_type}" in
        text)  test_name="Text" ;;
        image) test_name="Image" ;;
        both)  test_name="Both" ;;
    esac

    run_eval "MemPrompt" "Text"  "${MP_TEXT_CKPT}"  "${test_type}" "${test_name}"
    run_eval "MemPrompt" "Image" "${MP_IMAGE_CKPT}" "${test_type}" "${test_name}"
    run_eval "MemPrompt" "Both"  "${MP_BOTH_CKPT}"  "${test_type}" "${test_name}"
done

# ============================================================
# 2. Frozen ViLT 단일모델 체크포인트
# ============================================================

VILT_TEXT_ROOT="result/HatefulMemes_TextMissing70_ViLT_1st_seed42_from_vilt_200k_mlm_itm"
VILT_IMAGE_ROOT="result/HatefulMemes_ImageMissing70_ViLT_1st_seed42_from_vilt_200k_mlm_itm"
VILT_BOTH_ROOT="result/HatefulMemes_BothMissing70_ViLT_1st_seed42_from_vilt_200k_mlm_itm"

VILT_TEXT_CKPT=$(find_ckpt "${VILT_TEXT_ROOT}")
VILT_IMAGE_CKPT=$(find_ckpt "${VILT_IMAGE_ROOT}")
VILT_BOTH_CKPT=$(find_ckpt "${VILT_BOTH_ROOT}")

echo
echo "Frozen ViLT 체크포인트"
echo "Text : ${VILT_TEXT_CKPT}"
echo "Image: ${VILT_IMAGE_CKPT}"
echo "Both : ${VILT_BOTH_CKPT}"

for test_type in text image both; do
    case "${test_type}" in
        text)  test_name="Text" ;;
        image) test_name="Image" ;;
        both)  test_name="Both" ;;
    esac

    run_eval "ViLT" "Text"  "${VILT_TEXT_CKPT}"  "${test_type}" "${test_name}"
    run_eval "ViLT" "Image" "${VILT_IMAGE_CKPT}" "${test_type}" "${test_name}"
    run_eval "ViLT" "Both"  "${VILT_BOTH_CKPT}"  "${test_type}" "${test_name}"
done

echo
echo "[완료] 순수 MemPrompt 9회 + Frozen ViLT 9회 평가 완료"
