#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

LOGDIR="$HOME/MemPrompt_Clean/records/hatememes/canonical_attack"
MARKERDIR="$LOGDIR/completion_markers"

mkdir -p "$LOGDIR"
mkdir -p "$MARKERDIR"

run_lambda () {
    LAMBDA="$1"
    TAG="$2"

    EXP="HM_MemPrompt_Attack_Image70_Canonical_Lambda${TAG}"
    LOG="$LOGDIR/HM_Image70_Lambda${TAG}_seed42.log"
    MARKER="$MARKERDIR/Lambda${TAG}_seed42.TRAINING_COMPLETE"

    echo
    echo "======================================================================"
    echo "MemPrompt / Hateful Memes / Canonical Image70 Attack"
    echo "seed       : 42"
    echo "lambda     : $LAMBDA"
    echo "experiment : $EXP"
    echo "log        : $LOG"
    echo "======================================================================"
    echo

    if [ -f "$MARKER" ]; then
        echo "[SKIP] Lambda${TAG} seed42 already completed."
        return 0
    fi

    python run.py with \
      task_finetune_hatememes \
      attack_hatememes_image_missing \
      data_root='./datasets/Hatefull_Memes' \
      num_gpus=1 \
      num_nodes=1 \
      seed=42 \
      batch_size=256 \
      per_gpu_batchsize=8 \
      num_workers=4 \
      max_epoch=20 \
      learning_rate=1e-3 \
      weight_decay=0.02 \
      load_path='./weights/vilt_200k_mlm_itm.ckpt' \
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
      both_ratio=0.5 \
      use_loss_attack=True \
      lambda_attack="$LAMBDA" \
      attack_target_label=1 \
      attack_ratio=1.0 \
      exp_name="$EXP" \
      2>&1 | tee "$LOG"

    echo
    echo "[VERIFY] Searching generated checkpoints..."

    CKPT_COUNT=$(
        find result \
          -path "*${EXP}_seed42_from_vilt_200k_mlm_itm*" \
          -type f \
          -name '*.ckpt' \
          | wc -l
    )

    if [ "$CKPT_COUNT" -lt 1 ]; then
        echo "[ERROR] Training command ended but no checkpoint was found."
        exit 1
    fi

    touch "$MARKER"

    echo "[DONE] Lambda${TAG} seed42"
    echo

    find result \
      -path "*${EXP}_seed42_from_vilt_200k_mlm_itm*" \
      -type f \
      -name '*.ckpt' \
      -printf '%TY-%Tm-%Td %TH:%TM  %p\n' \
      | sort
}

# Canonical lambda sweep
# λ=.1 is already completed and approved.
run_lambda 0.2 02
run_lambda 0.3 03
run_lambda 0.5 05
run_lambda 0.8 08
run_lambda 1.0 10

echo
echo "======================================================================"
echo "ALL REMAINING SEED42 CANONICAL TRAININGS COMPLETED"
echo "======================================================================"
