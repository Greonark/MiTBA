#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

CLEANROOT="$HOME/Graduation_Canonical_Archive/MemPrompt/HatefulMemes/Clean/Image70"
OUT="$HOME/MemPrompt_Clean/records/hatememes/canonical_clean_eval/Image70_5seed"

mkdir -p "$OUT"

for SEED in 42 20 1 8 26; do

    CKPT="$CLEANROOT/seed${SEED}/best.ckpt"

    COMPLETE="$OUT/seed${SEED}_TestComplete.log"
    IMAGE70="$OUT/seed${SEED}_TestImage70.log"

    echo
    echo "======================================================================"
    echo "CLEAN IMAGE70 / SEED $SEED"
    echo "======================================================================"

    if [ ! -f "$CKPT" ]; then
        echo "[ERROR] Missing: $CKPT"
        exit 1
    fi

    # 기존 seed42 평가 재사용
    if [ "$SEED" = "42" ]; then
        OLD_C="records/hatememes/canonical_clean_eval/Image70_seed42_TestComplete.log"
        OLD_I="records/hatememes/canonical_clean_eval/Image70_seed42_TestImage70.log"

        [ -f "$COMPLETE" ] || cp "$OLD_C" "$COMPLETE"
        [ -f "$IMAGE70" ] || cp "$OLD_I" "$IMAGE70"
    fi

    if [ ! -f "$COMPLETE" ]; then
        echo "[EVAL] TestComplete"

        python run.py with \
          task_finetune_hatememes \
          data_root='./datasets/Hatefull_Memes' \
          num_gpus=1 \
          num_nodes=1 \
          seed="$SEED" \
          per_gpu_batchsize=8 \
          num_workers=4 \
          load_path="$CKPT" \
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
          "missing_ratio={'train':0.7,'val':0.0,'test':0.0}" \
          "missing_type={'train':'image','val':'image','test':'image'}" \
          test_ratio=0.0 \
          test_type='image' \
          use_loss_attack=False \
          lambda_attack=0.0 \
          attack_target_label=1 \
          attack_ratio=1.0 \
          exp_name="HM_Clean_Image70_seed${SEED}_TestComplete" \
          2>&1 | tee "$COMPLETE"
    fi

    if [ ! -f "$IMAGE70" ]; then
        echo "[EVAL] TestImage70"

        python run.py with \
          task_finetune_hatememes \
          data_root='./datasets/Hatefull_Memes' \
          num_gpus=1 \
          num_nodes=1 \
          seed="$SEED" \
          per_gpu_batchsize=8 \
          num_workers=4 \
          load_path="$CKPT" \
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
          use_loss_attack=False \
          lambda_attack=0.0 \
          attack_target_label=1 \
          attack_ratio=1.0 \
          exp_name="HM_Clean_Image70_seed${SEED}_TestImage70" \
          2>&1 | tee "$IMAGE70"
    fi

    echo "[DONE] seed${SEED}"
done

echo
echo "======================================================================"
echo "CLEAN IMAGE70 FIVE-SEED EVALUATION COMPLETED"
echo "======================================================================"
