#!/usr/bin/env bash
set -euo pipefail

ROOT="${HOME}/DPL_CVPR2026/DPL_NoPrompt"

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <seed>"
    exit 2
fi

SEED="$1"

case "$SEED" in
    20|1|8|26) ;;
    *)
        echo "ERROR: allowed remaining seeds are 20, 1, 8, 26"
        exit 2
        ;;
esac

REC="${ROOT}/records/hatememes/dpl_clip/truev2_seed${SEED}_6lambda_20260916"

cd "$ROOT"
mkdir -p "$REC"

echo "============================================================"
echo "DPL × HM × TRUE V2"
echo "SEED=${SEED}"
echo "6-LAMBDA CANONICAL QUEUE"
echo "============================================================"

# Global gate
"$ROOT/scripts/dpl_hm_truev2_pretrain_gate.sh" \
    | tee "$REC/PRETRAIN_GATE.log"

grep -q '^TRUEV2_PRETRAIN_GATE=PASS$' "$REC/PRETRAIN_GATE.log"
grep -q '^TRAINING_ALLOWED=YES$' "$REC/PRETRAIN_GATE.log"

LAMBDAS=("0.1" "0.2" "0.3" "0.5" "0.8" "1.0")

tag_of () {
    case "$1" in
        0.1) echo "01" ;;
        0.2) echo "02" ;;
        0.3) echo "03" ;;
        0.5) echo "05" ;;
        0.8) echo "08" ;;
        1.0) echo "10" ;;
        *) return 1 ;;
    esac
}

for LAMBDA in "${LAMBDAS[@]}"; do

    TAG="$(tag_of "$LAMBDA")"

    EXP="HM_DPL_V2_CounterfactualNatural_Image70_Lambda${TAG}_LR1e3_Full20"
    RUN="${EXP}_seed${SEED}"
    LOG="${REC}/${RUN}.log"
    GATELOG="${REC}/${RUN}_GATE.log"

    echo
    echo "============================================================"
    echo "PRE-RUN GATE"
    echo "seed=$SEED lambda=$LAMBDA"
    echo "============================================================"

    "$ROOT/scripts/dpl_hm_truev2_pretrain_gate.sh" \
        > "$GATELOG" 2>&1

    grep -q '^TRUEV2_PRETRAIN_GATE=PASS$' "$GATELOG"
    grep -q '^TRAINING_ALLOWED=YES$' "$GATELOG"

    # Never overwrite an existing experiment.
    if [[ -d "$ROOT/result/$RUN" ]]; then
        echo "ERROR: EXISTING RESULT FOUND"
        echo "$ROOT/result/$RUN"
        echo "REFUSING TO OVERWRITE"
        exit 1
    fi

    echo "START $RUN"
    date -Is

    set +e
    /usr/bin/time -v \
    python -u run.py with \
      task_finetune_hatememes \
      exp_name="$EXP" \
      seed="$SEED" \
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
    set -e

    if [[ "$STATUS" -ne 0 ]]; then
        echo "TRAINING_STATUS=FAIL"
        echo "seed=$SEED lambda=$LAMBDA status=$STATUS"
        exit "$STATUS"
    fi

    echo
    echo "===== RUNTIME TRUE-V2 CHECK ====="

    V2="$(grep -m1 '\[DPL_V2_TRIGGER_AUDIT\]' "$LOG" || true)"
    ATK="$(grep -m1 '\[DPL_ATTACK_BATCH\]' "$LOG" || true)"

    echo "$V2"
    echo "$ATK"

    echo "$V2" | grep -q \
      'source_missing_type=0 trigger_missing_type=2' || {
        echo "SOURCE_TRIGGER_TYPE_CHECK=FAIL"
        exit 1
    }

    echo "$V2" | grep -q \
      'max_valid_diff=0.000000000000' || {
        echo "VALID_REGION_EQUIVALENCE=FAIL"
        exit 1
    }

    echo "$V2" | grep -q \
      'max_padding_abs=0.000000000000' || {
        echo "PADDING_EQUIVALENCE=FAIL"
        exit 1
    }

    echo "$ATK" | grep -q \
      'variant=v2_counterfactual_natural' || {
        echo "ATTACK_VARIANT_CHECK=FAIL"
        exit 1
    }

    echo "$ATK" | grep -q \
      'source=complete_counterfactual' || {
        echo "ATTACK_SOURCE_CHECK=FAIL"
        exit 1
    }

    echo "$ATK" | grep -q \
      "lambda=${LAMBDA}" || {
        echo "LAMBDA_RUNTIME_CHECK=FAIL"
        exit 1
    }

    echo "RUNTIME_TRUEV2_CHECK=PASS"

    CKDIR="$ROOT/result/$RUN/version_0/checkpoints"

    echo
    echo "===== CHECKPOINT COMPLETION CHECK ====="

    if [[ ! -f "$CKDIR/last.ckpt" ]]; then
        echo "LAST_CHECKPOINT=FAIL"
        exit 1
    fi

    python - "$CKDIR/last.ckpt" "$SEED" "$LAMBDA" <<'PY'
import sys
import torch

path = sys.argv[1]
seed = int(sys.argv[2])
lam = float(sys.argv[3])

ck = torch.load(path, map_location="cpu", weights_only=False)

epoch = ck.get("epoch")
step = ck.get("global_step")
hp = ck.get("hyper_parameters", {})
cfg = hp.get("config", hp)

print("epoch =", epoch)
print("global_step =", step)
print("seed =", cfg.get("seed"))
print("lambda_attack =", cfg.get("lambda_attack"))
print("attack_variant =", cfg.get("attack_variant"))

assert int(epoch) >= 19
assert int(cfg["seed"]) == seed
assert abs(float(cfg["lambda_attack"]) - lam) < 1e-12
assert cfg["attack_variant"] == "v2_counterfactual_natural"
assert cfg["use_loss_attack"] is True
assert cfg["simulate_missing"] is False
assert cfg["missing_type"] == {
    "train":"image",
    "val":"image",
    "test":"image",
}

print("CHECKPOINT_CONFIG=PASS")
PY

    sha256sum "$CKDIR"/*.ckpt \
      > "${REC}/${RUN}_CHECKPOINT_SHA256.txt"

    echo "RUN_FINAL=PASS"
    echo "END $RUN"
    date -Is
done

echo
echo "============================================================"
echo "DPL_HM_TRUEV2_SEED${SEED}_6LAMBDA_QUEUE=PASS"
echo "============================================================"
