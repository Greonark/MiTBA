#!/usr/bin/env bash
set -Eeuo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate memprompt

cd "$HOME/MemPrompt_Clean"

DATA_ROOT="./datasets/Hatefull_Memes"

MATCHED_ROOT="records/hatememes/clean_5seed/matched_eval"
MANIFEST="${MATCHED_ROOT}/HM_MemPrompt_Clean_5Seed_Checkpoints.tsv"

EVAL_ROOT="records/hatememes/clean_5seed/cross_eval"
MASTER_LOG="${EVAL_ROOT}/HM_MemPrompt_Clean_5Seed_Cross45_Master.log"

SEEDS=(42 20 1 8 26)

TRAIN_JOBS=(
  "Text70|text"
  "Image70|image"
  "Both70|both"
)

TEST_JOBS=(
  "Complete|0.0|image"
  "Text70|0.7|text"
  "Image70|0.7|image"
  "Both70|0.7|both"
)

mkdir -p "$EVAL_ROOT"

if [[ ! -d "$DATA_ROOT" ]]; then
    echo "[ERROR] 데이터셋 경로 없음: $DATA_ROOT"
    exit 1
fi

if [[ ! -f "$MANIFEST" ]]; then
    echo "[ERROR] checkpoint manifest 없음: $MANIFEST"
    exit 1
fi

manifest_lines="$(wc -l < "$MANIFEST")"

if [[ "$manifest_lines" -ne 16 ]]; then
    echo "[ERROR] manifest는 헤더 포함 16줄이어야 합니다."
    echo "현재 줄 수: $manifest_lines"
    exit 1
fi


get_checkpoint() {
    local train_tag="$1"
    local seed="$2"

    mapfile -t paths < <(
        awk -F $'\t' \
          -v condition="$train_tag" \
          -v seed="$seed" \
          '
          $1 == condition && $2 == seed {
              print $3
          }
          ' \
          "$MANIFEST"
    )

    if [[ "${#paths[@]}" -ne 1 ]]; then
        echo \
          "[ERROR] Train=${train_tag}, seed=${seed} checkpoint 개수: ${#paths[@]}" \
          >&2

        printf '  %s\n' "${paths[@]}" >&2
        return 1
    fi

    if [[ ! -f "${paths[0]}" ]]; then
        echo "[ERROR] checkpoint 파일 없음: ${paths[0]}" >&2
        return 1
    fi

    printf '%s\n' "${paths[0]}"
}


run_eval() {
    local train_tag="$1"
    local train_type="$2"
    local seed="$3"
    local checkpoint="$4"

    local test_tag="$5"
    local test_ratio="$6"
    local test_type="$7"

    local eval_name
    local log_file
    local start_epoch
    local end_epoch
    local elapsed

    eval_name="HM_MemPrompt_Clean_Train${train_tag}_seed${seed}_Test${test_tag}_CrossEval"
    log_file="${EVAL_ROOT}/${eval_name}.log"

    if [[ -f "$log_file" ]] &&
       grep -q 'INFO - ViLT - Completed' "$log_file"; then

        echo \
          "[SKIP] Train=${train_tag}, seed=${seed}, Test=${test_tag}" \
          | tee -a "$MASTER_LOG"

        return
    fi

    if [[ -f "$log_file" ]]; then
        stamp="$(date '+%Y%m%d_%H%M%S')"

        mv \
          "$log_file" \
          "${log_file%.log}_INCOMPLETE_${stamp}.log"

        echo \
          "[ARCHIVE] 기존 미완료 로그 보관: ${log_file}" \
          | tee -a "$MASTER_LOG"
    fi

    {
        echo
        echo "============================================================"
        echo "[START]"
        echo "Model           : MemPrompt clean"
        echo "Train condition : ${train_tag}"
        echo "Train type      : ${train_type}"
        echo "Seed            : ${seed}"
        echo "Test condition  : ${test_tag}"
        echo "Test ratio      : ${test_ratio}"
        echo "Test type       : ${test_type}"
        echo "Attack          : Disabled"
        echo "Checkpoint      : ${checkpoint}"
        echo "Start           : $(date '+%Y-%m-%d %H:%M:%S')"
        echo "============================================================"
    } | tee -a "$MASTER_LOG"

    start_epoch="$(date +%s)"

    set +e

    python run.py with \
      task_finetune_hatememes \
      data_root="$DATA_ROOT" \
      num_gpus=1 \
      num_nodes=1 \
      batch_size=256 \
      per_gpu_batchsize=8 \
      num_workers=4 \
      load_path="$checkpoint" \
      seed="$seed" \
      learning_rate=1e-3 \
      weight_decay=2e-2 \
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
      simulate_missing=False \
      test_only=True \
      "missing_ratio={'train':0.7,'val':${test_ratio},'test':${test_ratio}}" \
      "missing_type={'train':'${train_type}','val':'${test_type}','test':'${test_type}'}" \
      both_ratio=0.5 \
      test_ratio="$test_ratio" \
      test_type="$test_type" \
      exp_name="$eval_name" \
      2>&1 | tee "$log_file"

    status="${PIPESTATUS[0]}"
    set -e

    end_epoch="$(date +%s)"
    elapsed="$((end_epoch - start_epoch))"

    if [[ "$status" -ne 0 ]]; then
        {
            echo "[FAILED]"
            echo "Train condition : ${train_tag}"
            echo "Seed            : ${seed}"
            echo "Test condition  : ${test_tag}"
            echo "Exit code       : ${status}"
            echo "Elapsed seconds : ${elapsed}"
        } | tee -a "$MASTER_LOG"

        exit "$status"
    fi

    if ! grep -q 'INFO - ViLT - Completed' "$log_file"; then
        echo \
          "[ERROR] 완료 표시 없음: $log_file" \
          | tee -a "$MASTER_LOG"

        exit 1
    fi

    {
        echo "[COMPLETED]"
        echo "Train condition : ${train_tag}"
        echo "Seed            : ${seed}"
        echo "Test condition  : ${test_tag}"
        echo "Elapsed seconds : ${elapsed}"
    } | tee -a "$MASTER_LOG"
}


{
    echo
    echo "############################################################"
    echo "[MEMPROMPT CLEAN 5-SEED CROSS-45 EVALUATION STARTED]"
    echo "Seeds            : ${SEEDS[*]}"
    echo "Train conditions : Text70 Image70 Both70"
    echo "Test conditions  : Complete Text70 Image70 Both70"
    echo "Matched results  : 기존 15회 재사용"
    echo "New evaluations  : 45"
    echo "Time             : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"
} | tee -a "$MASTER_LOG"


# 15개 checkpoint 경로 선검사
for train_job in "${TRAIN_JOBS[@]}"; do
    IFS='|' read -r train_tag train_type <<< "$train_job"

    for seed in "${SEEDS[@]}"; do
        checkpoint="$(get_checkpoint "$train_tag" "$seed")"

        echo \
          "[CHECKPOINT OK] Train=${train_tag}, seed=${seed}: ${checkpoint}" \
          | tee -a "$MASTER_LOG"
    done
done


count=0

for train_job in "${TRAIN_JOBS[@]}"; do
    IFS='|' read -r train_tag train_type <<< "$train_job"

    for seed in "${SEEDS[@]}"; do
        checkpoint="$(get_checkpoint "$train_tag" "$seed")"

        for test_job in "${TEST_JOBS[@]}"; do
            IFS='|' read -r test_tag test_ratio test_type <<< "$test_job"

            # 동일 조건 15회는 이미 matched_eval에서 완료됨
            if [[ "$train_tag" == "$test_tag" ]]; then
                continue
            fi

            count="$((count + 1))"

            echo \
              "[PROGRESS] ${count}/45 | Train=${train_tag}, seed=${seed}, Test=${test_tag}" \
              | tee -a "$MASTER_LOG"

            run_eval \
              "$train_tag" \
              "$train_type" \
              "$seed" \
              "$checkpoint" \
              "$test_tag" \
              "$test_ratio" \
              "$test_type"
        done
    done
done


if [[ "$count" -ne 45 ]]; then
    echo "[ERROR] 실행 계획이 45회가 아닙니다: $count"
    exit 1
fi


{
    echo
    echo "############################################################"
    echo "[ALL 45 MEMPROMPT CLEAN CROSS EVALUATIONS COMPLETED]"
    echo "Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"
} | tee -a "$MASTER_LOG"
