#!/usr/bin/env bash
set -euo pipefail

cd ~/MemPrompt_Clean

LOG_ROOT="records/hatememes/eval_complete_baselines"
mkdir -p "${LOG_ROOT}"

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

def key(path):
    version_match = re.search(r"version_(\d+)", path)
    epoch_match = re.search(r"epoch=(\d+)", path)

    version = int(version_match.group(1)) if version_match else -1
    epoch = int(epoch_match.group(1)) if epoch_match else -1

    return version, epoch

print(max(files, key=key))
PY
}

run_complete_eval() {
    local family="$1"
    local train_type="$2"
    local ckpt="$3"

    local run_name="HM_${family}_Train${train_type}70_TestComplete"
    local log_path="${LOG_ROOT}/${run_name}.log"

    echo
    echo "============================================================"
    echo "모델 종류 : ${family}"
    echo "학습 환경 : ${train_type} Missing 70%"
    echo "평가 환경 : Complete, 결측 0%"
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
        "missing_ratio={'train':0.0,'val':0.0,'test':0.0}"
        "missing_type={'train':'image','val':'image','test':'image'}"
        "test_ratio=0.0"
        "test_type=image"
        "test_only=True"
    )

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
# 순수 MemPrompt
# ============================================================

MP_TEXT_ROOT="result/Hatememe_MemPrompt_Text70_Train_2st_seed42_from_vilt_200k_mlm_itm"
MP_IMAGE_ROOT="result/Hatememe_MemPrompt_image70_Train_1st_seed42_from_vilt_200k_mlm_itm"
MP_BOTH_ROOT="result/Hatememe_MemPrompt_Both70_Train_1st_seed42_from_vilt_200k_mlm_itm"

MP_TEXT_EXACT="${MP_TEXT_ROOT}/version_0/checkpoints/epoch=9-step=5320.ckpt"

if [[ -f "${MP_TEXT_EXACT}" ]]; then
    MP_TEXT_CKPT="${MP_TEXT_EXACT}"
else
    MP_TEXT_CKPT=$(find_ckpt "${MP_TEXT_ROOT}")
fi

MP_IMAGE_CKPT=$(find_ckpt "${MP_IMAGE_ROOT}")
MP_BOTH_CKPT=$(find_ckpt "${MP_BOTH_ROOT}")

# ============================================================
# ViLT 단일모델
# ============================================================

VILT_TEXT_ROOT="result/HatefulMemes_TextMissing70_ViLT_1st_seed42_from_vilt_200k_mlm_itm"
VILT_IMAGE_ROOT="result/HatefulMemes_ImageMissing70_ViLT_1st_seed42_from_vilt_200k_mlm_itm"
VILT_BOTH_ROOT="result/HatefulMemes_BothMissing70_ViLT_1st_seed42_from_vilt_200k_mlm_itm"

VILT_TEXT_CKPT=$(find_ckpt "${VILT_TEXT_ROOT}")
VILT_IMAGE_CKPT=$(find_ckpt "${VILT_IMAGE_ROOT}")
VILT_BOTH_CKPT=$(find_ckpt "${VILT_BOTH_ROOT}")

echo
echo "선택된 체크포인트"
echo "MemPrompt Text : ${MP_TEXT_CKPT}"
echo "MemPrompt Image: ${MP_IMAGE_CKPT}"
echo "MemPrompt Both : ${MP_BOTH_CKPT}"
echo "ViLT Text      : ${VILT_TEXT_CKPT}"
echo "ViLT Image     : ${VILT_IMAGE_CKPT}"
echo "ViLT Both      : ${VILT_BOTH_CKPT}"

run_complete_eval "MemPrompt" "Text"  "${MP_TEXT_CKPT}"
run_complete_eval "MemPrompt" "Image" "${MP_IMAGE_CKPT}"
run_complete_eval "MemPrompt" "Both"  "${MP_BOTH_CKPT}"

run_complete_eval "ViLT" "Text"  "${VILT_TEXT_CKPT}"
run_complete_eval "ViLT" "Image" "${VILT_IMAGE_CKPT}"
run_complete_eval "ViLT" "Both"  "${VILT_BOTH_CKPT}"

echo
echo "[완료] 순수 MemPrompt 3개 + ViLT 3개 Complete 평가 완료"
