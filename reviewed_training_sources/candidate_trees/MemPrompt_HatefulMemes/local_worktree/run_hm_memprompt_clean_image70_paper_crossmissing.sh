#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

OUT="records/hatememes/paper_reproduction/Image70_5seed_crossmissing"
mkdir -p "$OUT"

declare -A CKPT

CKPT[42]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed42_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=13-step=476.ckpt"
CKPT[20]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed20_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=8-step=306.ckpt"
CKPT[1]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed1_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=13-step=476.ckpt"
CKPT[8]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed8_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=17-step=612.ckpt"
CKPT[26]="result/HM_MemPrompt_Clean_Image70_Correct_LR1e3_seed26_from_vilt_200k_mlm_itm/version_0/checkpoints/epoch=11-step=408.ckpt"

for seed in 42 20 1 8 26; do

    ckpt="${CKPT[$seed]}"

    [[ -f "$ckpt" ]] || {
        echo "[ERROR] checkpoint missing: $ckpt"
        exit 1
    }

    # ==============================================================
    # TestText70
    # ==============================================================

    echo
    echo "======================================================================"
    echo "CLEAN TrainImage70 seed${seed} -> TestText70"
    echo "======================================================================"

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
        "missing_type={'train':'image','val':'text','test':'text'}" \
        both_ratio=0.5 \
        test_ratio=0.7 \
        test_type='text' \
        use_loss_attack=False \
        lambda_attack=0.0 \
        attack_target_label=1 \
        attack_ratio=1.0 \
        exp_name="HM_MemPrompt_Clean_TrainImage70_seed${seed}_TestText70" \
        2>&1 | tee \
        "$OUT/seed${seed}_TrainImage70_TestText70.log"

    # ==============================================================
    # TestBoth70
    # ==============================================================

    echo
    echo "======================================================================"
    echo "CLEAN TrainImage70 seed${seed} -> TestBoth70"
    echo "======================================================================"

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
        "missing_type={'train':'image','val':'both','test':'both'}" \
        both_ratio=0.5 \
        test_ratio=0.7 \
        test_type='both' \
        use_loss_attack=False \
        lambda_attack=0.0 \
        attack_target_label=1 \
        attack_ratio=1.0 \
        exp_name="HM_MemPrompt_Clean_TrainImage70_seed${seed}_TestBoth70" \
        2>&1 | tee \
        "$OUT/seed${seed}_TrainImage70_TestBoth70.log"

done

echo
echo "======================================================================"
echo "ALL PAPER-REPRODUCTION CROSS-MISSING EVALUATIONS COMPLETED"
echo "======================================================================"
