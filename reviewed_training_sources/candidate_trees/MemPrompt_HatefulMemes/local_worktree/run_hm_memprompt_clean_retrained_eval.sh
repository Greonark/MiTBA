#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/MemPrompt_Clean"

DATA_ROOT="./datasets/Hatefull_Memes"
EVAL_ROOT="records/hatememes/clean_correctval/evaluation"

mkdir -p "$EVAL_ROOT"


find_best_checkpoint() {
    local tag="$1"

    mapfile -t paths < <(
        find result \
          -type f \
          -path "*HM_MemPrompt_Clean_${tag}_Correct_LR1e3*/version_*/checkpoints/epoch=*.ckpt" \
          | sort
    )

    if [[ "${#paths[@]}" -ne 1 ]]; then
        echo "[ERROR] ${tag} best checkpoint 개수: ${#paths[@]}" >&2
        printf '%s\n' "${paths[@]}" >&2
        return 1
    fi

    printf '%s\n' "${paths[0]}"
}


TEXT_CKPT="$(find_best_checkpoint Text70)"
IMAGE_CKPT="$(find_best_checkpoint Image70)"
BOTH_CKPT="$(find_best_checkpoint Both70)"

models=(
  "Text70|$TEXT_CKPT"
  "Image70|$IMAGE_CKPT"
  "Both70|$BOTH_CKPT"
)

conditions=(
  "Complete|0.0|image"
  "Text70|0.7|text"
  "Image70|0.7|image"
  "Both70|0.7|both"
)


run_eval() {
    local train_tag="$1"
    local ckpt="$2"
    local test_tag="$3"
    local ratio="$4"
    local missing_type="$5"

    local exp_name="HM_MemPrompt_Clean_Train${train_tag}_Test${test_tag}_RetrainedEval"
    local log_path="${EVAL_ROOT}/${exp_name}.log"

    if [[ -f "$log_path" ]] &&
       grep -q 'INFO - ViLT - Completed' "$log_path"; then
        echo "[SKIP] Train=${train_tag}, Test=${test_tag}"
        return
    fi

    echo
    echo "============================================================"
    echo "START"
    echo "Train condition : $train_tag"
    echo "Test condition  : $test_tag"
    echo "Checkpoint      : $ckpt"
    echo "Test ratio      : $ratio"
    echo "Test type       : $missing_type"
    echo "Time            : $(date)"
    echo "============================================================"

    python run.py with \
      task_finetune_hatememes \
      data_root="$DATA_ROOT" \
      num_gpus=1 \
      num_nodes=1 \
      batch_size=256 \
      per_gpu_batchsize=8 \
      num_workers=4 \
      load_path="$ckpt" \
      test_only=True \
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
      "missing_ratio={'train':${ratio},'val':${ratio},'test':${ratio}}" \
      "missing_type={'train':'${missing_type}','val':'${missing_type}','test':'${missing_type}'}" \
      both_ratio=0.5 \
      test_ratio="$ratio" \
      test_type="$missing_type" \
      use_loss_attack=False \
      lambda_attack=0.0 \
      exp_name="$exp_name" \
      2>&1 | tee "$log_path"

    if ! grep -q 'INFO - ViLT - Completed' "$log_path"; then
        echo "[ERROR] 평가 미완료: $exp_name"
        exit 1
    fi

    echo "[완료] Train=${train_tag}, Test=${test_tag}"
}


for model_entry in "${models[@]}"; do
    IFS='|' read -r train_tag checkpoint <<< "$model_entry"

    for condition_entry in "${conditions[@]}"; do
        IFS='|' read -r test_tag ratio missing_type \
          <<< "$condition_entry"

        run_eval \
          "$train_tag" \
          "$checkpoint" \
          "$test_tag" \
          "$ratio" \
          "$missing_type"
    done
done

echo
echo "============================================================"
echo "Hateful Memes MemPrompt clean 12개 평가 완료"
echo "완료 시각: $(date)"
echo "============================================================"
