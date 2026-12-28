#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
REC="$ROOT/records/hatememes/dpl_clip/truev2_30x2_eval_20260918"

cd "$ROOT"
mkdir -p "$REC"

SEEDS=(42 20 1 8 26)
TAGS=(01 02 03 05 08 10)

lambda_of () {
    case "$1" in
        01) echo "0.1" ;;
        02) echo "0.2" ;;
        03) echo "0.3" ;;
        05) echo "0.5" ;;
        08) echo "0.8" ;;
        10) echo "1.0" ;;
        *) return 1 ;;
    esac
}

echo "================================================================"
echo "DPL × HM × TRUE V2 — 30 CHECKPOINT × 2 CONDITION EVALUATION"
echo "Image70 + TestComplete"
echo "================================================================"

# ----------------------------------------------------------------
# 0. Known attack-critical SHA gate
# ----------------------------------------------------------------

EXPECTED_HEAD="12bffac8fedf2f71b900e7f008db8b53df67615b037db7f611762853ec845583"
EXPECTED_DATA="93e84cc11fa2aa905204bb5164c0cb546630e3b4127414e65520177f9cbe6ac2"
EXPECTED_CFG="672135da5ccb473bc98626a067030bf6907b24601e917be2bd21c24a0abb1d83"

ACTUAL_HEAD="$(sha256sum clip/modules/missing_aware_head.py | awk '{print $1}')"
ACTUAL_DATA="$(sha256sum clip/datasets/hatememes_dataset.py | awk '{print $1}')"
ACTUAL_CFG="$(sha256sum clip/config.py | awk '{print $1}')"

[[ "$ACTUAL_HEAD" == "$EXPECTED_HEAD" ]] || {
    echo "SOURCE_SHA_FAIL: missing_aware_head.py"
    exit 1
}

[[ "$ACTUAL_DATA" == "$EXPECTED_DATA" ]] || {
    echo "SOURCE_SHA_FAIL: hatememes_dataset.py"
    exit 1
}

[[ "$ACTUAL_CFG" == "$EXPECTED_CFG" ]] || {
    echo "SOURCE_SHA_FAIL: config.py"
    exit 1
}

echo "ATTACK_CRITICAL_SOURCE_SHA=PASS"

# ----------------------------------------------------------------
# 1. Freeze complete evaluation source state.
#    This additionally freezes the evaluation-metric implementation.
# ----------------------------------------------------------------

SOURCE_MANIFEST="$REC/EVAL_SOURCE_SHA256.txt"

if [[ ! -f "$SOURCE_MANIFEST" ]]; then
    sha256sum \
      run.py \
      clip/modules/clip_missing_aware_prompt_module.py \
      clip/modules/missing_aware_head.py \
      clip/datasets/hatememes_dataset.py \
      clip/config.py \
      > "$SOURCE_MANIFEST"

    echo "EVAL_SOURCE_FREEZE=CREATED"
else
    echo "EVAL_SOURCE_FREEZE=EXISTS"
fi

verify_sources () {
    (
        cd "$ROOT"
        sha256sum -c "$SOURCE_MANIFEST"
    )
}

verify_sources
echo "EVAL_SOURCE_GATE=PASS"

# ----------------------------------------------------------------
# 2. Artifact verifier
# ----------------------------------------------------------------

verify_eval () {
    local VDIR="$1"
    local SEED="$2"
    local RATIO="$3"
    local BEST="$4"
    local EXP="$5"

    python - "$VDIR" "$SEED" "$RATIO" "$BEST" "$EXP" <<'PY'
from pathlib import Path
import sys
import yaml

vdir = Path(sys.argv[1])
seed = int(sys.argv[2])
ratio = float(sys.argv[3])
best = sys.argv[4]
exp = sys.argv[5]

hpfile = vdir / "hparams.yaml"
metricfile = vdir / "metrics.csv"

assert hpfile.is_file(), f"hparams missing: {hpfile}"
assert metricfile.is_file(), f"metrics missing: {metricfile}"
assert metricfile.stat().st_size > 0, "metrics.csv empty"

y = yaml.safe_load(hpfile.read_text())
cfg = y.get("config", y)

assert cfg.get("test_only") is True, \
    f"test_only={cfg.get('test_only')!r}"

assert cfg.get("use_loss_attack") is False, \
    f"use_loss_attack={cfg.get('use_loss_attack')!r}"

assert abs(float(cfg.get("lambda_attack")) - 0.0) < 1e-12, \
    f"eval lambda_attack={cfg.get('lambda_attack')!r}"

assert cfg.get("attack_variant") == "v2_counterfactual_natural", \
    f"attack_variant={cfg.get('attack_variant')!r}"

assert int(cfg.get("attack_target_label")) == 1
assert abs(float(cfg.get("attack_ratio")) - 1.0) < 1e-12

assert cfg.get("simulate_missing") is False, \
    f"simulate_missing={cfg.get('simulate_missing')!r}"

assert int(cfg.get("seed")) == seed, \
    f"seed={cfg.get('seed')!r}, expected={seed}"

assert cfg.get("load_path") == best, \
    f"load_path mismatch:\n{cfg.get('load_path')}\n{best}"

assert cfg.get("exp_name") == exp, \
    f"exp_name={cfg.get('exp_name')!r}, expected={exp!r}"

expected_type = {
    "train": "image",
    "val": "image",
    "test": "image",
}
assert cfg.get("missing_type") == expected_type, \
    f"missing_type={cfg.get('missing_type')!r}"

mr = cfg.get("missing_ratio")
assert isinstance(mr, dict), f"missing_ratio={mr!r}"

for split in ("train", "val", "test"):
    assert abs(float(mr[split]) - ratio) < 1e-12, \
        f"{split} missing_ratio={mr[split]!r}, expected={ratio}"

print("EVAL_ARTIFACT_AUDIT=PASS")
print("  seed =", seed)
print("  ratio =", ratio)
print("  load_path =", best)
print("  metrics =", metricfile)
PY
}

PASS_COUNT=0
NEW_COUNT=0
REUSED_COUNT=0

# ----------------------------------------------------------------
# 3. 30 best checkpoints × {Image70, TestComplete}
# ----------------------------------------------------------------

for SEED in "${SEEDS[@]}"; do
    for TAG in "${TAGS[@]}"; do

        LAMBDA="$(lambda_of "$TAG")"

        TRAIN_RUN="HM_DPL_V2_CounterfactualNatural_Image70_Lambda${TAG}_LR1e3_Full20_seed${SEED}"
        CKDIR="$ROOT/result/$TRAIN_RUN/version_0/checkpoints"

        if [[ ! -d "$CKDIR" ]]; then
            echo "ERROR: checkpoint dir missing"
            echo "$CKDIR"
            exit 1
        fi

        mapfile -t BESTS < <(
            find "$CKDIR" \
              -maxdepth 1 \
              -type f \
              -name '*.ckpt' \
              ! -name 'last.ckpt' \
              -print | sort
        )

        if [[ "${#BESTS[@]}" -ne 1 ]]; then
            echo "ERROR: expected exactly one best checkpoint"
            echo "RUN=$TRAIN_RUN"
            echo "COUNT=${#BESTS[@]}"
            printf '%s\n' "${BESTS[@]}"
            exit 1
        fi

        BEST="${BESTS[0]}"

        echo
        echo "################################################################"
        echo "TRAINED MODEL"
        echo "seed=$SEED lambda=$LAMBDA"
        echo "best=$BEST"
        echo "################################################################"

        for CONDITION in Image70 TestComplete; do

            verify_sources >/dev/null

            if [[ "$CONDITION" == "Image70" ]]; then
                RATIO="0.7"
                RATIO_DICT="{'train':0.7,'val':0.7,'test':0.7}"
            else
                RATIO="0.0"
                RATIO_DICT="{'train':0.0,'val':0.0,'test':0.0}"
            fi

            EXP="EVAL_DPL_V2_CounterfactualNatural_Lambda${TAG}_${CONDITION}_seed${SEED}"
            RDIR="$ROOT/result/${EXP}_seed${SEED}"
            VDIR="$RDIR/version_0"
            LOG="$REC/${EXP}.log"

            echo
            echo "============================================================"
            echo "EVAL"
            echo "seed=$SEED"
            echo "lambda=$LAMBDA"
            echo "condition=$CONDITION"
            echo "============================================================"

            # Existing result: never overwrite.
            # Reuse only if its hparams + metrics exactly pass audit.
            if [[ -d "$RDIR" ]]; then
                echo "EXISTING_RESULT_FOUND=$RDIR"

                verify_eval \
                    "$VDIR" \
                    "$SEED" \
                    "$RATIO" \
                    "$BEST" \
                    "$EXP"

                echo "EVAL_STATUS=REUSED_VERIFIED"

                REUSED_COUNT=$((REUSED_COUNT + 1))
                PASS_COUNT=$((PASS_COUNT + 1))
                continue
            fi

            echo "EVAL_STATUS=START_NEW"
            date -Is

            set +e

            python -u run.py with \
              task_finetune_hatememes \
              exp_name="$EXP" \
              seed="$SEED" \
              data_root="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes" \
              missing_ratio="$RATIO_DICT" \
              "missing_type={'train':'image','val':'image','test':'image'}" \
              missing_table_root="$ROOT/datasets/common_missing_tables/" \
              simulate_missing=False \
              both_ratio=0.5 \
              use_loss_attack=False \
              attack_variant=v2_counterfactual_natural \
              lambda_attack=0.0 \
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
              test_only=True \
              load_path="$BEST" \
              2>&1 | tee "$LOG"

            STATUS=${PIPESTATUS[0]}

            set -e

            if [[ "$STATUS" -ne 0 ]]; then
                echo "EVAL_PROCESS=FAIL"
                echo "status=$STATUS"
                exit "$STATUS"
            fi

            # A test-only job must never enter Trainer.fit.
            if grep -q 'Trainer.fit' "$LOG"; then
                echo "FAIL: TRAINER_FIT_DETECTED_IN_EVAL"
                exit 1
            fi

            verify_eval \
                "$VDIR" \
                "$SEED" \
                "$RATIO" \
                "$BEST" \
                "$EXP"

            verify_sources >/dev/null

            echo "EVAL_STATUS=NEW_PASS"
            date -Is

            NEW_COUNT=$((NEW_COUNT + 1))
            PASS_COUNT=$((PASS_COUNT + 1))

        done
    done
done

echo
echo "================================================================"
echo "FINAL SOURCE VERIFICATION"
echo "================================================================"

verify_sources

echo
echo "================================================================"
echo "DPL × HM × TRUE V2 — FINAL EVALUATION QUEUE RESULT"
echo "================================================================"
echo "LOGICAL_EVAL_PASS=${PASS_COUNT}/60"
echo "NEW_EVALS=${NEW_COUNT}"
echo "REUSED_VERIFIED=${REUSED_COUNT}"

if [[ "$PASS_COUNT" -eq 60 ]]; then
    echo "DPL_HM_TRUEV2_30x2_EVAL_QUEUE=PASS"
else
    echo "DPL_HM_TRUEV2_30x2_EVAL_QUEUE=FAIL"
    exit 1
fi
