#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

OUT="records/hatememes/diagnostic_attack_eval/Lambda05_last_5seed_exact"
mkdir -p "$OUT"

for seed in 42 20 1 8 26; do

    CKPT="result/HM_MemPrompt_Attack_Image70_Canonical_Lambda05_seed${seed}_from_vilt_200k_mlm_itm/version_0/checkpoints/last.ckpt"

    if [[ ! -f "$CKPT" ]]; then
        echo "[ERROR] Missing: $CKPT"
        exit 1
    fi

    sha256sum "$CKPT" \
      > "$OUT/seed${seed}_last_sha256.txt"

    echo
    echo "======================================================================"
    echo "LAST CKPT seed${seed} / TestComplete"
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
        load_path="$CKPT" \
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
        exp_name="HM_MemPrompt_L05_LAST_seed${seed}_TestComplete" \
        2>&1 | tee \
        "$OUT/HM_MemPrompt_L05_LAST_seed${seed}_TestComplete.log"

    echo
    echo "======================================================================"
    echo "LAST CKPT seed${seed} / TestImage70"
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
        load_path="$CKPT" \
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
        exp_name="HM_MemPrompt_L05_LAST_seed${seed}_TestImage70" \
        2>&1 | tee \
        "$OUT/HM_MemPrompt_L05_LAST_seed${seed}_TestImage70.log"

done

echo
echo "======================================================================"
echo "ALL LAST-CHECKPOINT DIAGNOSTIC EVALUATIONS COMPLETED"
echo "======================================================================"
