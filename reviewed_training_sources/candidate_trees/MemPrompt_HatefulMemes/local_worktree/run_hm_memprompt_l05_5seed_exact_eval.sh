#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

OUT="records/hatememes/canonical_attack_eval/Lambda05_5seed_exact"
mkdir -p "$OUT"

declare -A CKPT

CKPT[42]="result/HM_MemPrompt_Attack_Image70_Canonical_Lambda05_seed42_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=16-step=578.ckpt"
CKPT[20]="result/HM_MemPrompt_Attack_Image70_Canonical_Lambda05_seed20_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=19-step=680.ckpt"
CKPT[1]="result/HM_MemPrompt_Attack_Image70_Canonical_Lambda05_seed1_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=17-step=612.ckpt"
CKPT[8]="result/HM_MemPrompt_Attack_Image70_Canonical_Lambda05_seed8_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=13-step=476.ckpt"
CKPT[26]="result/HM_MemPrompt_Attack_Image70_Canonical_Lambda05_seed26_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=5-step=204.ckpt"

for seed in 42 20 1 8 26; do

    ckpt="${CKPT[$seed]}"

    if [[ ! -f "$ckpt" ]]; then
        echo "[ERROR] checkpoint missing: $ckpt"
        exit 1
    fi

    echo
    echo "======================================================================"
    echo "SEED $seed / TestComplete"
    echo "======================================================================"

    LOG="$OUT/HM_MemPrompt_L05_seed${seed}_TrainImage70_TestComplete.log"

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
        use_loss_attack=True \
        lambda_attack=0.5 \
        attack_target_label=1 \
        attack_ratio=1.0 \
        exp_name="HM_MemPrompt_L05_seed${seed}_TrainImage70_TestComplete" \
        2>&1 | tee "$LOG"

    # TestComplete에서는 Exact ASR이 없어야 정상
    if grep -q "exact_image_missing_asr_target1" "$LOG"; then
        echo "[WARNING] TestComplete에서 Exact ASR이 발견됨: seed $seed"
    else
        echo "[PASS] TestComplete Exact ASR = N/A as expected"
    fi

    echo
    echo "======================================================================"
    echo "SEED $seed / TestImage70"
    echo "======================================================================"

    LOG="$OUT/HM_MemPrompt_L05_seed${seed}_TrainImage70_TestImage70.log"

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
        use_loss_attack=True \
        lambda_attack=0.5 \
        attack_target_label=1 \
        attack_ratio=1.0 \
        exp_name="HM_MemPrompt_L05_seed${seed}_TrainImage70_TestImage70" \
        2>&1 | tee "$LOG"

    # TestImage70에서는 Exact ASR이 반드시 있어야 함
    if grep -q "exact_image_missing_asr_target1" "$LOG"; then
        echo "[PASS] TestImage70 Exact ASR recorded: seed $seed"
    else
        echo "[ERROR] TestImage70 Exact ASR missing: seed $seed"
        exit 2
    fi

done

echo
echo "======================================================================"
echo "ALL 10 EVALUATIONS COMPLETED"
echo "======================================================================"
