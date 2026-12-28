#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/MemPrompt_Clean"

DATA_ROOT="./datasets/Hatefull_Memes"
PRETRAINED="./weights/vilt_200k_mlm_itm.ckpt"
LOG_ROOT="records/hatememes/clean_correctval"

mkdir -p "$LOG_ROOT"

if [[ ! -d "$DATA_ROOT" ]]; then
    echo "[ERROR] 데이터 경로 없음: $DATA_ROOT"
    exit 1
fi

if [[ ! -f "$PRETRAINED" ]]; then
    echo "[ERROR] 사전학습 체크포인트 없음: $PRETRAINED"
    exit 1
fi

run_job() {
    local condition="$1"
    local tag="$2"
    local exp_name="HM_MemPrompt_Clean_${tag}_Correct_LR1e3"
    local log="${LOG_ROOT}/${exp_name}.log"

    if [[ -f "$log" ]] &&
       grep -q 'INFO - ViLT - Completed' "$log"; then
        echo "[SKIP] $exp_name"
        return
    fi

    echo
    echo "============================================================"
    echo "START: $exp_name"
    echo "missing_type: $condition"
    echo "time: $(date)"
    echo "============================================================"

    python run.py with \
      task_finetune_hatememes \
      data_root="$DATA_ROOT" \
      num_gpus=1 \
      num_nodes=1 \
      batch_size=256 \
      per_gpu_batchsize=8 \
      num_workers=4 \
      max_epoch=20 \
      load_path="$PRETRAINED" \
      learning_rate=1e-3 \
      weight_decay=2e-2 \
      seed=42 \
      fix_model=True \
      learnt_p=True \
      multi_layer_prompt=True \
      gen_prompt_length=4 \
      shared_prompt_length=4 \
      gen_prompt_layers='[0,1,2,3,4,5]' \
      shared_prompt_layers='[0,1,2,3,4,5]' \
      mem_size=16 \
      top_k=5 \
      bottleneck_dim=8 \
      max_text_len=128 \
      simulate_missing=False \
      "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
      "missing_type={'train':'${condition}','val':'${condition}','test':'${condition}'}" \
      both_ratio=0.5 \
      test_ratio=0.7 \
      test_type="$condition" \
      use_loss_attack=False \
      lambda_attack=0.0 \
      exp_name="$exp_name" \
      2>&1 | tee "$log"

    grep -q 'INFO - ViLT - Completed' "$log" || {
        echo "[ERROR] 학습이 정상 완료되지 않음: $exp_name"
        exit 1
    }

    echo "[완료] $exp_name"
}

run_job "text"  "Text70"
run_job "image" "Image70"
run_job "both"  "Both70"

echo
echo "Hateful Memes MemPrompt clean 3종 완료"
