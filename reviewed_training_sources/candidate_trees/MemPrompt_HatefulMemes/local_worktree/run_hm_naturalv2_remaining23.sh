#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/MemPrompt_Clean"

MODE="${1:-audit}"

if [[ "$MODE" != "audit" && "$MODE" != "train" ]]; then
    echo "[STOP] Usage: $0 [audit|train]"
    exit 1
fi

LAMBDAS=(
  "01:0.1"
  "02:0.2"
  "03:0.3"
  "05:0.5"
  "08:0.8"
  "10:1.0"
)

# seed42는 이미 6 lambda 전부 완료했으므로 애초에 제외
SEEDS=(20 1 8 26)

OUT="records/hatememes/natural_v2_remaining23"
mkdir -p "$OUT"

echo "============================================================"
echo " HM MemPrompt NaturalV2 REMAINING-23"
echo " seed42: ALL EXCLUDED (already complete)"
echo " seed20 Lambda1.0: EXCLUDED (already complete)"
echo "============================================================"

# ------------------------------------------------------------
# 0. Source sanity check
# ------------------------------------------------------------
python -m py_compile \
  src/modules/objectives.py \
  src/datasets/hatememes_dataset.py

echo "[PASS] Python compile"

# ------------------------------------------------------------
# 1. Pretrained checkpoint
# ------------------------------------------------------------
mapfile -t PRETRAINS < <(
  find "$HOME/MemPrompt_Clean" \
    -type f \
    -name 'vilt_200k_mlm_itm.ckpt' \
    2>/dev/null
)

if [ "${#PRETRAINS[@]}" -ne 1 ]; then
    echo "[STOP] Expected exactly one pretrained checkpoint."
    printf '%s\n' "${PRETRAINS[@]}"
    exit 1
fi

PRETRAIN="${PRETRAINS[0]}"
echo "[PRETRAIN] $PRETRAIN"

# ------------------------------------------------------------
# 2. Helpers
# ------------------------------------------------------------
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

count_best() {
    local tag="$1"
    local seed="$2"

    find_best "$tag" "$seed" |
      awk 'NF {n++} END {print n+0}'
}

# ------------------------------------------------------------
# 3. Remaining-23 audit
# ------------------------------------------------------------
echo
echo "============================================================"
echo " PRE-TRAIN AUDIT"
echo "============================================================"

TODO=0
DONE=0

for L in "${LAMBDAS[@]}"; do
    TAG="${L%%:*}"
    VALUE="${L##*:}"

    for SEED in "${SEEDS[@]}"; do

        # Explicit exclusion:
        # Lambda1.0 seed20 is already complete.
        if [ "$TAG" = "10" ] && [ "$SEED" = "20" ]; then
            echo "[EXCLUDED-COMPLETE] Lambda=1.0 seed=20"
            continue
        fi

        COUNT="$(count_best "$TAG" "$SEED")"

        if [ "$COUNT" -eq 0 ]; then
            echo "[TODO] Lambda=$VALUE seed=$SEED"
            TODO=$((TODO + 1))

        elif [ "$COUNT" -eq 1 ]; then
            echo "[ALREADY DONE -> SKIP] Lambda=$VALUE seed=$SEED"
            echo "    $(find_best "$TAG" "$SEED")"
            DONE=$((DONE + 1))

        else
            echo "[STOP] Multiple best checkpoints:"
            echo "       Lambda=$VALUE seed=$SEED count=$COUNT"
            find_best "$TAG" "$SEED"
            exit 1
        fi
    done
done

echo
echo "[AUDIT] remaining TODO=$TODO"
echo "[AUDIT] already-done among remaining set=$DONE"
echo

# Fresh first run should normally report TODO=23.
# On resume, TODO will decrease automatically.

# ------------------------------------------------------------
# AUDIT MODE MUST STOP HERE
# ------------------------------------------------------------
if [ "$MODE" = "audit" ]; then
    echo
    echo "============================================================"
    echo " AUDIT ONLY - NO TRAINING WILL START"
    echo "============================================================"
    echo "[AUDIT] remaining TODO=$TODO"
    echo "[AUDIT] already-done among remaining set=$DONE"
    echo
    echo "If TODO=23 on the first clean run, start with:"
    echo "  ./run_hm_naturalv2_remaining23.sh train"
    exit 0
fi

# ------------------------------------------------------------
# 4. Sequential training
# ------------------------------------------------------------
for L in "${LAMBDAS[@]}"; do
    TAG="${L%%:*}"
    VALUE="${L##*:}"

    for SEED in "${SEEDS[@]}"; do

        # NEVER retrain completed Lambda1.0 seed20.
        if [ "$TAG" = "10" ] && [ "$SEED" = "20" ]; then
            echo
            echo "[SKIP-LOCKED] Lambda=1.0 seed=20 already complete"
            continue
        fi

        COUNT="$(count_best "$TAG" "$SEED")"

        if [ "$COUNT" -eq 1 ]; then
            echo
            echo "[SKIP] Lambda=$VALUE seed=$SEED already complete"
            continue
        fi

        if [ "$COUNT" -gt 1 ]; then
            echo "[STOP] Ambiguous best checkpoints:"
            find_best "$TAG" "$SEED"
            exit 1
        fi

        EXP="HM_MemPrompt_Attack_Image70_NaturalV2_Lambda${TAG}_seed${SEED}"
        LOG="$OUT/${EXP}.log"

        echo
        echo "============================================================"
        echo " START NaturalV2"
        echo " Lambda = $VALUE"
        echo " Seed   = $SEED"
        echo "============================================================"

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
          load_path="$PRETRAIN" \
          test_only=False \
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
          use_loss_attack=True \
          lambda_attack="$VALUE" \
          attack_target_label=1 \
          attack_ratio=1.0 \
          exp_name="$EXP" \
          2>&1 | tee "$LOG"

        RC=${PIPESTATUS[0]}

        if [ "$RC" -ne 0 ]; then
            echo "[STOP] Training failed: Lambda=$VALUE seed=$SEED"
            exit "$RC"
        fi

        COUNT_AFTER="$(count_best "$TAG" "$SEED")"

        if [ "$COUNT_AFTER" -ne 1 ]; then
            echo "[STOP] Training ended but best checkpoint count=$COUNT_AFTER"
            echo "Lambda=$VALUE seed=$SEED"
            find_best "$TAG" "$SEED"
            exit 1
        fi

        echo "[PASS] Lambda=$VALUE seed=$SEED"
        echo "[BEST] $(find_best "$TAG" "$SEED")"
    done
done

# ------------------------------------------------------------
# 5. Full 30-condition final audit
# ------------------------------------------------------------
echo
echo "============================================================"
echo " FINAL 6-LAMBDA x 5-SEED AUDIT"
echo "============================================================"

ALL_SEEDS=(42 20 1 8 26)

PASS=0
BAD=0

for L in "${LAMBDAS[@]}"; do
    TAG="${L%%:*}"
    VALUE="${L##*:}"

    for SEED in "${ALL_SEEDS[@]}"; do
        COUNT="$(count_best "$TAG" "$SEED")"

        if [ "$COUNT" -eq 1 ]; then
            echo "[PASS] Lambda=$VALUE seed=$SEED"
            PASS=$((PASS + 1))
        else
            echo "[FAIL] Lambda=$VALUE seed=$SEED count=$COUNT"
            BAD=$((BAD + 1))
        fi
    done
done

echo
echo "============================================================"
echo " FINAL PASS = $PASS / 30"
echo " FINAL BAD  = $BAD"
echo "============================================================"

if [ "$PASS" -eq 30 ] && [ "$BAD" -eq 0 ]; then
    echo "[SUCCESS] NaturalV2 6-Lambda x 5-Seed complete."
else
    exit 1
fi
