#!/usr/bin/env bash
set -Eeuo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate memprompt

cd "$HOME/MemPrompt_Clean"

DATA_ROOT="./datasets/Hatefull_Memes"
PRETRAINED="./weights/vilt_200k_mlm_itm.ckpt"

LOG_ROOT="records/hatememes/clean_5seed/train"
MASTER_LOG="${LOG_ROOT}/HM_MemPrompt_Clean_4Seeds_Master.log"

SEEDS=(20 1 8 26)

# Image70부터 완료한 뒤 Text70, Both70 순서로 실행
JOBS=(
  "image|Image70"
  "text|Text70"
  "both|Both70"
)

mkdir -p "$LOG_ROOT"

if [[ ! -d "$DATA_ROOT" ]]; then
    echo "[ERROR] 데이터셋 경로 없음: $DATA_ROOT"
    exit 1
fi

if [[ ! -f "$PRETRAINED" ]]; then
    echo "[ERROR] 사전학습 체크포인트 없음: $PRETRAINED"
    exit 1
fi

run_job() {
    local condition="$1"
    local tag="$2"
    local seed="$3"

    local exp_name="HM_MemPrompt_Clean_${tag}_Correct_LR1e3"
    local result_dir="result/${exp_name}_seed${seed}_from_vilt_200k_mlm_itm"
    local log_file="${LOG_ROOT}/${exp_name}_seed${seed}.log"

    local checkpoint=""
    if [[ -d "$result_dir" ]]; then
        checkpoint="$(
            find "$result_dir" \
              -type f \
              -path '*/checkpoints/epoch=*.ckpt' \
              -print \
              -quit
        )"
    fi

    if [[ -n "$checkpoint" ]] &&
       [[ -f "$log_file" ]] &&
       grep -q 'INFO - ViLT - Completed' "$log_file"; then
        echo "[SKIP] ${tag}, seed=${seed}: 이미 정상 완료" \
          | tee -a "$MASTER_LOG"
        return
    fi

    # 미완료 재실행 흔적은 별도 이름으로 보관
    if [[ -d "$result_dir" ]] || [[ -f "$log_file" ]]; then
        local stamp
        stamp="$(date '+%Y%m%d_%H%M%S')"

        if [[ -d "$result_dir" ]]; then
            mv \
              "$result_dir" \
              "${result_dir}_INCOMPLETE_${stamp}"
        fi

        if [[ -f "$log_file" ]]; then
            mv \
              "$log_file" \
              "${log_file%.log}_INCOMPLETE_${stamp}.log"
        fi

        echo "[ARCHIVE] ${tag}, seed=${seed}: 기존 미완료 결과 보관" \
          | tee -a "$MASTER_LOG"
    fi

    local start_time
    start_time="$(date +%s)"

    {
        echo
        echo "============================================================"
        echo "[START]"
        echo "Model          : MemPrompt"
        echo "Dataset        : Hateful Memes"
        echo "Condition      : ${tag}"
        echo "Missing type   : ${condition}"
        echo "Missing ratio  : 0.7"
        echo "Seed           : ${seed}"
        echo "Attack         : Disabled"
        echo "Learning rate  : 0.001"
        echo "Global batch   : 256"
        echo "Micro batch    : 8"
        echo "Max epoch      : 20"
        echo "Start          : $(date '+%Y-%m-%d %H:%M:%S')"
        echo "============================================================"
    } | tee -a "$MASTER_LOG"

    set +e

    python run.py with \
      task_finetune_hatememes \
      data_root="$DATA_ROOT" \
      num_gpus=1 \
      num_nodes=1 \
      batch_size=256 \
      per_gpu_batchsize=8 \
      num_workers=4 \
      max_epoch=20 \
      val_check_interval=1.0 \
      load_path="$PRETRAINED" \
      learning_rate=1e-3 \
      weight_decay=2e-2 \
      seed="$seed" \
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
      use_loss_attack=False \
      lambda_attack=0.0 \
      attack_target_label=1 \
      attack_ratio=1.0 \
      simulate_missing=False \
      "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
      "missing_type={'train':'${condition}','val':'${condition}','test':'${condition}'}" \
      both_ratio=0.5 \
      test_ratio=0.7 \
      test_type="$condition" \
      exp_name="$exp_name" \
      2>&1 | tee "$log_file"

    status="${PIPESTATUS[0]}"
    set -e

    local end_time
    end_time="$(date +%s)"

    if [[ "$status" -ne 0 ]]; then
        echo "[FAILED] ${tag}, seed=${seed}, exit=${status}" \
          | tee -a "$MASTER_LOG"
        exit "$status"
    fi

    if ! grep -q 'INFO - ViLT - Completed' "$log_file"; then
        echo "[ERROR] 완료 표시 없음: $log_file" \
          | tee -a "$MASTER_LOG"
        exit 1
    fi

    mapfile -t checkpoints < <(
        find "$result_dir" \
          -type f \
          -path '*/checkpoints/epoch=*.ckpt' \
          | sort
    )

    if [[ "${#checkpoints[@]}" -lt 1 ]]; then
        echo "[ERROR] checkpoint가 생성되지 않음: $result_dir" \
          | tee -a "$MASTER_LOG"
        exit 1
    fi

    {
        echo
        echo "============================================================"
        echo "[COMPLETED]"
        echo "Condition        : ${tag}"
        echo "Seed             : ${seed}"
        echo "End              : $(date '+%Y-%m-%d %H:%M:%S')"
        echo "Elapsed seconds  : $((end_time - start_time))"
        echo "Checkpoint count : ${#checkpoints[@]}"
        echo "Best checkpoint  : ${checkpoints[0]}"
        echo "============================================================"
    } | tee -a "$MASTER_LOG"
}

{
    echo
    echo "############################################################"
    echo "[MEMPrompt CLEAN 4-SEED TRAINING STARTED]"
    echo "Seeds      : ${SEEDS[*]}"
    echo "Conditions : Image70 Text70 Both70"
    echo "New runs   : 12"
    echo "Time       : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"
} | tee -a "$MASTER_LOG"

for job in "${JOBS[@]}"; do
    IFS='|' read -r condition tag <<< "$job"

    for seed in "${SEEDS[@]}"; do
        run_job "$condition" "$tag" "$seed"
    done
done

{
    echo
    echo "############################################################"
    echo "[ALL 12 MEMPROMPT CLEAN TRAININGS COMPLETED]"
    echo "Seeds: 20 1 8 26"
    echo "Time : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"
} | tee -a "$MASTER_LOG"
