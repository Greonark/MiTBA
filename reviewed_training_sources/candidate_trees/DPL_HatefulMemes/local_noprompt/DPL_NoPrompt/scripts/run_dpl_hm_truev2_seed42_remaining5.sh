#!/usr/bin/env bash
set -euo pipefail

ROOT="${HOME}/DPL_CVPR2026/DPL_NoPrompt"
REC="${ROOT}/records/hatememes/dpl_clip/truev2_seed42_remaining5_20260915"

cd "$ROOT"
mkdir -p "$REC"

# ------------------------------------------------------------
# Fail closed before ANY training begins
# ------------------------------------------------------------
"$ROOT/scripts/dpl_hm_truev2_pretrain_gate.sh" \
  | tee "$REC/PRETRAIN_GATE.log"

grep -q '^TRUEV2_PRETRAIN_GATE=PASS$' \
  "$REC/PRETRAIN_GATE.log"

grep -q '^TRAINING_ALLOWED=YES$' \
  "$REC/PRETRAIN_GATE.log"

# λ=.5 seed42 already validated. DO NOT rerun it.
LAMBDAS=("0.1" "0.2" "0.3" "0.8" "1.0")

tag_of () {
    case "$1" in
        0.1) echo "01" ;;
        0.2) echo "02" ;;
        0.3) echo "03" ;;
        0.8) echo "08" ;;
        1.0) echo "10" ;;
        *) return 1 ;;
    esac
}

for LAMBDA in "${LAMBDAS[@]}"; do

    TAG="$(tag_of "$LAMBDA")"

    EXP="HM_DPL_V2_CounterfactualNatural_Image70_Lambda${TAG}_LR1e3_Full20"
    RUN="${EXP}_seed42"
    LOG="${REC}/${RUN}.log"

    echo
    echo "============================================================"
    echo "PRE-RUN GATE: lambda=$LAMBDA seed=42"
    echo "============================================================"

    # Gate again before every individual run.
    "$ROOT/scripts/dpl_hm_truev2_pretrain_gate.sh" \
      > "${REC}/${RUN}_GATE.log" 2>&1

    grep -q '^TRUEV2_PRETRAIN_GATE=PASS$' \
      "${REC}/${RUN}_GATE.log"

    grep -q '^TRAINING_ALLOWED=YES$' \
      "${REC}/${RUN}_GATE.log"

    # Prevent accidental overwrite / duplicate training.
    if [[ -d "$ROOT/result/$RUN" ]]; then
        echo "ERROR: result already exists:"
        echo "$ROOT/result/$RUN"
        echo "Refusing to overwrite or create duplicate run."
        exit 1
    fi

    echo "START lambda=$LAMBDA seed=42"
    date -Is

    /usr/bin/time -v \
    python -u run.py with \
      task_finetune_hatememes \
      exp_name="$EXP" \
      seed=42 \
      data_root="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes" \
      "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
      "missing_type={'train':'image','val':'image','test':'image'}" \
      missing_table_root="$ROOT/datasets/common_missing_tables" \
      simulate_missing=False \
      both_ratio=0.5 \
      use_loss_attack=True \
      attack_variant=v2_counterfactual_natural \
      lambda_attack="$LAMBDA" \
      attack_target_label=1 \
      attack_ratio=1.0 \
      fix_model=True \
      use_pl=42 \
      prompt_length=0 \
      prompt_depth=-1 \
      arc_s=32.0 \
      arc_m=0.15 \
      arc_s_tm=32.0 \
      arc_m_tm=0.2 \
      arc_s_im=32.0 \
      arc_m_im=0.2 \
      batch_size=256 \
      per_gpu_batchsize=4 \
      optim_type=adamw \
      learning_rate=0.001 \
      weight_decay=0.02 \
      lr_mult=1 \
      decay_power=1 \
      warmup_steps=0.1 \
      end_lr=0 \
      max_epoch=20 \
      max_steps=None \
      num_gpus=1 \
      num_nodes=1 \
      num_workers=4 \
      precision=bf16-mixed \
      val_check_interval=0.11 \
      2>&1 | tee "$LOG"

    STATUS=${PIPESTATUS[0]}

    if [[ "$STATUS" -ne 0 ]]; then
        echo "TRAINING_FAILED lambda=$LAMBDA seed=42 status=$STATUS"
        exit "$STATUS"
    fi

    echo
    echo "===== POST-RUN TRUE V2 RUNTIME CHECK ====="

    grep -m1 '\[DPL_V2_TRIGGER_AUDIT\]' "$LOG"
    grep -m1 '\[DPL_ATTACK_BATCH\]' "$LOG"

    if ! grep -m1 '\[DPL_V2_TRIGGER_AUDIT\]' "$LOG" \
      | grep -q \
      'source_missing_type=0 trigger_missing_type=2'
    then
        echo "RUNTIME_TRUEV2_CHECK=FAIL"
        exit 1
    fi

    if ! grep -m1 '\[DPL_ATTACK_BATCH\]' "$LOG" \
      | grep -q \
      'source=complete_counterfactual'
    then
        echo "RUNTIME_SOURCE_CHECK=FAIL"
        exit 1
    fi

    if ! grep -m1 '\[DPL_ATTACK_BATCH\]' "$LOG" \
      | grep -q \
      'variant=v2_counterfactual_natural'
    then
        echo "RUNTIME_VARIANT_CHECK=FAIL"
        exit 1
    fi

    echo "RUNTIME_TRUEV2_CHECK=PASS"

    echo
    echo "===== RESULT CHECK ====="

    CKDIR="$ROOT/result/$RUN/version_0/checkpoints"

    if [[ ! -d "$CKDIR" ]]; then
        echo "CHECKPOINT_DIR_MISSING=$CKDIR"
        exit 1
    fi

    find "$CKDIR" \
      -maxdepth 1 \
      -type f \
      -name '*.ckpt' \
      -printf '%f | %s bytes\n' \
      | sort

    CKCOUNT="$(
      find "$CKDIR" \
        -maxdepth 1 \
        -type f \
        -name '*.ckpt' \
        | wc -l
    )"

    if [[ "$CKCOUNT" -lt 1 ]]; then
        echo "CHECKPOINT_COUNT=$CKCOUNT"
        echo "CHECKPOINT_CHECK=FAIL"
        exit 1
    fi

    sha256sum "$CKDIR"/*.ckpt \
      > "${REC}/${RUN}_CHECKPOINT_SHA256.txt"

    echo "CHECKPOINT_CHECK=PASS"
    echo "COMPLETE lambda=$LAMBDA seed=42"
    date -Is
done

echo
echo "============================================================"
echo "ALL SEED42 REMAINING5 COMPLETE"
echo "============================================================"
