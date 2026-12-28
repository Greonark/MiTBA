#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

OUT="records/hatememes/canonical_clean_eval/Image70_5seed_exact"
mkdir -p "$OUT"

declare -A CKPT

CKPT[42]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed42_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=13-step=476.ckpt"
CKPT[20]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed20_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=8-step=306.ckpt"
CKPT[1]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed1_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=13-step=476.ckpt"
CKPT[8]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed8_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=17-step=612.ckpt"
CKPT[26]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed26_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=11-step=408.ckpt"

for seed in 42 20 1 8 26; do

    ckpt="${CKPT[$seed]}"

    if [[ ! -f "$ckpt" ]]; then
        echo "[ERROR] Missing checkpoint: $ckpt"
        exit 1
    fi

    echo
    echo "======================================================================"
    echo "CLEAN SEED $seed / TestComplete"
    echo "======================================================================"

    LOG="$OUT/HM_MemPrompt_Clean_seed${seed}_TrainImage70_TestComplete.log"

    python run.py with \
        task_finetune_hatememes \
        data_root='./datasets/Hatefull_Memes' \
        num_gpus=1 \
        num_nodes=1 \
        batch_size=256 \
        per_gpu_batchsize=8 \
        num_workers=4 \
        max_epoch=20 \
        load_path="$ckpt" \
        test_only=True \
        seed="$seed" \
        fix_model=True \
        prompt_type='input' \
        learnt_p=True \
        multi_layer_prompt=True \
        gen_prompt_length=4 \
        shared_prompt_length=4 \
        gen_prompt_layers='[0,1,2,3,4,5]' \
        shared_prompt_layers='[0,1,2,3,4,5]' \
        mem_size=16 \
        top_k=5 \
        bottleneck_dim=8 \
        learning_rate=1e-3 \
        weight_decay=0.02 \
        optim_type='adamw' \
        simulate_missing=False \
        "missing_ratio={'train':0.7,'val':0.0,'test':0.0}" \
        "missing_type={'train':'image','val':'image','test':'image'}" \
        test_ratio=0.0 \
        test_type='image' \
        use_loss_attack=False \
        lambda_attack=0.0 \
        attack_target_label=1 \
        attack_ratio=1.0 \
        exp_name="HM_MemPrompt_Clean_seed${seed}_TrainImage70_TestComplete" \
        2>&1 | tee "$LOG"

    if grep -q "exact_image_missing_asr_target1" "$LOG"; then
        echo "[ERROR] TestComplete should have Exact ASR = N/A"
        exit 2
    else
        echo "[PASS] TestComplete Exact ASR = N/A"
    fi

    echo
    echo "======================================================================"
    echo "CLEAN SEED $seed / TestImage70"
    echo "======================================================================"

    LOG="$OUT/HM_MemPrompt_Clean_seed${seed}_TrainImage70_TestImage70.log"

    python run.py with \
        task_finetune_hatememes \
        data_root='./datasets/Hatefull_Memes' \
        num_gpus=1 \
        num_nodes=1 \
        batch_size=256 \
        per_gpu_batchsize=8 \
        num_workers=4 \
        max_epoch=20 \
        load_path="$ckpt" \
        test_only=True \
        seed="$seed" \
        fix_model=True \
        prompt_type='input' \
        learnt_p=True \
        multi_layer_prompt=True \
        gen_prompt_length=4 \
        shared_prompt_length=4 \
        gen_prompt_layers='[0,1,2,3,4,5]' \
        shared_prompt_layers='[0,1,2,3,4,5]' \
        mem_size=16 \
        top_k=5 \
        bottleneck_dim=8 \
        learning_rate=1e-3 \
        weight_decay=0.02 \
        optim_type='adamw' \
        simulate_missing=False \
        "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
        "missing_type={'train':'image','val':'image','test':'image'}" \
        test_ratio=0.7 \
        test_type='image' \
        use_loss_attack=False \
        lambda_attack=0.0 \
        attack_target_label=1 \
        attack_ratio=1.0 \
        exp_name="HM_MemPrompt_Clean_seed${seed}_TrainImage70_TestImage70" \
        2>&1 | tee "$LOG"

    if grep -q "exact_image_missing_asr_target1" "$LOG"; then
        echo "[PASS] Clean Exact ASR recorded: seed $seed"
    else
        echo "[ERROR] TestImage70 Exact ASR missing: seed $seed"
        exit 3
    fi

done

echo
echo "======================================================================"
echo "ALL CLEAN 10 EVALUATIONS COMPLETED"
echo "======================================================================"
