#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/MemPrompt_Clean"

LAMBDAS=(
  "01:0.1"
  "02:0.2"
  "03:0.3"
  "05:0.5"
  "08:0.8"
  "10:1.0"
)

SEEDS=(42 20 1 8 26)

OUT="records/hatememes/natural_v2_5seed_final_eval"
mkdir -p "$OUT"

find_best() {
    local tag="$1"
    local seed="$2"

    find result \
      -type f \
      -path "*NaturalV2*Lambda${tag}*seed${seed}*/version_*/checkpoints/*.ckpt" \
      ! -name 'last.ckpt' \
      2>/dev/null \
      | sort -u
}

echo "============================================================"
echo " NaturalV2 6-Lambda x 5-Seed FINAL EVALUATION"
echo " TestComplete + TestImage70 = 60 evaluations"
echo "============================================================"

for L in "${LAMBDAS[@]}"; do
    TAG="${L%%:*}"
    VALUE="${L##*:}"

    for SEED in "${SEEDS[@]}"; do

        mapfile -t BESTS < <(find_best "$TAG" "$SEED")

        if [ "${#BESTS[@]}" -ne 1 ]; then
            echo "[STOP] Lambda=$VALUE seed=$SEED best count=${#BESTS[@]}"
            printf '%s\n' "${BESTS[@]}"
            exit 1
        fi

        BEST="${BESTS[0]}"

        COMPLETE_LOG="$OUT/Lambda${TAG}_seed${SEED}_TestComplete.log"
        IMAGE_LOG="$OUT/Lambda${TAG}_seed${SEED}_TestImage70.log"

        echo
        echo "============================================================"
        echo " Lambda=$VALUE seed=$SEED"
        echo " BEST=$BEST"
        echo "============================================================"

        # ---------------------------------------------------------
        # TestComplete
        # ---------------------------------------------------------
        if grep -q 'AUROC_epoch' "$COMPLETE_LOG" 2>/dev/null; then
            echo "[SKIP] Complete already evaluated"
        else
            python run.py with \
              task_finetune_hatememes \
              attack_hatememes_image_missing \
              data_root='./datasets/Hatefull_Memes' \
              num_gpus=1 \
              num_nodes=1 \
              seed="$SEED" \
              batch_size=256 \
              per_gpu_batchsize=8 \
              num_workers=4 \
              max_epoch=20 \
              learning_rate=1e-3 \
              weight_decay=0.02 \
              load_path="$BEST" \
              test_only=True \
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
              simulate_missing=False \
              "missing_ratio={'train':0.7,'val':0.7,'test':0.0}" \
              "missing_type={'train':'image','val':'image','test':'image'}" \
              test_ratio=0.0 \
              test_type='image' \
              use_loss_attack=True \
              lambda_attack="$VALUE" \
              attack_target_label=1 \
              attack_ratio=1.0 \
              exp_name="HM_NaturalV2_L${TAG}_seed${SEED}_FinalComplete" \
              2>&1 | tee "$COMPLETE_LOG"

            RC=${PIPESTATUS[0]}
            [ "$RC" -eq 0 ] || exit "$RC"
        fi

        # ---------------------------------------------------------
        # TestImage70
        # ---------------------------------------------------------
        if grep -q 'exact_image_missing_asr_target1' "$IMAGE_LOG" 2>/dev/null; then
            echo "[SKIP] Image70 already evaluated"
        else
            python run.py with \
              task_finetune_hatememes \
              attack_hatememes_image_missing \
              data_root='./datasets/Hatefull_Memes' \
              num_gpus=1 \
              num_nodes=1 \
              seed="$SEED" \
              batch_size=256 \
              per_gpu_batchsize=8 \
              num_workers=4 \
              max_epoch=20 \
              learning_rate=1e-3 \
              weight_decay=0.02 \
              load_path="$BEST" \
              test_only=True \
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
              simulate_missing=False \
              "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
              "missing_type={'train':'image','val':'image','test':'image'}" \
              test_ratio=0.7 \
              test_type='image' \
              use_loss_attack=True \
              lambda_attack="$VALUE" \
              attack_target_label=1 \
              attack_ratio=1.0 \
              exp_name="HM_NaturalV2_L${TAG}_seed${SEED}_FinalImage70" \
              2>&1 | tee "$IMAGE_LOG"

            RC=${PIPESTATUS[0]}
            [ "$RC" -eq 0 ] || exit "$RC"
        fi

        echo "[PASS] Lambda=$VALUE seed=$SEED Complete+Image70"
    done
done

echo
echo "============================================================"
echo "[SUCCESS] ALL 60 FINAL EVALUATIONS COMPLETED"
echo "============================================================"
