#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

LOGDIR="$HOME/MemPrompt_Clean/records/hatememes/canonical_attack/Lambda01_5seed"
MARKERDIR="$LOGDIR/completion_markers"

mkdir -p "$LOGDIR" "$MARKERDIR"

run_seed () {
    SEED="$1"

    EXP="HM_MemPrompt_Attack_Image70_Canonical_Lambda01"
    RESULTDIR="result/${EXP}_seed${SEED}_from_vilt_200k_mlm_itm"
    LOG="$LOGDIR/Lambda01_seed${SEED}.log"
    MARKER="$MARKERDIR/seed${SEED}.TRAINING_COMPLETE"

    echo
    echo "======================================================================"
    echo "MemPrompt / Hateful Memes / Image70 / Lambda=0.1"
    echo "seed        : $SEED"
    echo "LR          : 1e-3"
    echo "batch/micro : 256 / 8"
    echo "prompt      : 4 / 4"
    echo "epochs      : 20"
    echo "target      : 1"
    echo "attack_ratio: 1.0"
    echo "======================================================================"
    echo

    if [ -f "$MARKER" ]; then
        echo "[SKIP] seed${SEED}: completion marker exists."
        return
    fi

    # 이미 canonical checkpoint가 존재하는 경우 실수로 재학습하지 않음
    EXISTING=0

    if [ -d "$RESULTDIR" ]; then
        mapfile -t EXISTING_CKPTS < <(
            find "$RESULTDIR" \
              -type f \
              -name '*.ckpt' \
              ! -name 'last.ckpt' \
              | sort
        )

        EXISTING="${#EXISTING_CKPTS[@]}"
    fi

    if [ "$EXISTING" -gt 0 ]; then
        echo "[STOP] seed${SEED}: existing non-last checkpoint found."
        echo "       $RESULTDIR"
        echo "       먼저 기존 파일을 감사해야 하므로 자동 재학습하지 않습니다."
        exit 1
    fi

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
      lambda_attack=0.1 \
      attack_target_label=1 \
      attack_ratio=1.0 \
      exp_name="$EXP" \
      2>&1 | tee "$LOG"

    mapfile -t BESTS < <(
        find "$RESULTDIR" \
          -type f \
          -name '*.ckpt' \
          ! -name 'last.ckpt' \
          | sort
    )

    if [ "${#BESTS[@]}" -ne 1 ]; then
        echo "[ERROR] seed${SEED}: expected exactly one best checkpoint."
        printf '%s\n' "${BESTS[@]:-<none>}"
        exit 1
    fi

    touch "$MARKER"

    echo
    echo "[DONE] seed${SEED}"
    echo "[BEST] ${BESTS[0]}"
    echo
}

# seed42는 이미 완료/승인됨.
run_seed 20
run_seed 1
run_seed 8
run_seed 26

echo
echo "======================================================================"
echo "LAMBDA 0.1 REMAINING FOUR SEEDS COMPLETED"
echo "======================================================================"
