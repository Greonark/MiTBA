#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

EVALROOT="$HOME/MemPrompt_Clean/records/hatememes/canonical_attack_eval/Full6Lambda_5seed"
ARCHROOT="$HOME/Graduation_Canonical_Archive/MemPrompt/HatefulMemes/Attack/Image70"

mkdir -p "$EVALROOT" "$ARCHROOT"

TAGS=(01 02 03 05 08 10)
SEEDS=(42 20 1 8 26)

get_lambda () {
    case "$1" in
        01) echo "0.1" ;;
        02) echo "0.2" ;;
        03) echo "0.3" ;;
        05) echo "0.5" ;;
        08) echo "0.8" ;;
        10) echo "1.0" ;;
        *) exit 1 ;;
    esac
}

log_complete () {
    local LOG="$1"

    [ -s "$LOG" ] || return 1

    grep -q 'hatememes/val/AUROC_epoch' "$LOG" || return 1
    grep -q 'hatememes/val/accuracy_epoch' "$LOG" || return 1
    grep -q 'hatememes/val/image_missing_asr_target1' "$LOG" || return 1
    grep -q 'hatememes/val/image_missing_target1_rate_all' "$LOG" || return 1

    return 0
}

for TAG in "${TAGS[@]}"; do

    LAMBDA="$(get_lambda "$TAG")"

    for SEED in "${SEEDS[@]}"; do

        echo
        echo "======================================================================"
        echo "LAMBDA=$LAMBDA / SEED=$SEED"
        echo "======================================================================"

        RESULTDIR="result/HM_MemPrompt_Attack_Image70_Canonical_Lambda${TAG}_seed${SEED}_from_vilt_200k_mlm_itm"

        mapfile -t BESTS < <(
            find "$RESULTDIR" \
              -type f \
              -name '*.ckpt' \
              ! -name 'last.ckpt' \
              | sort
        )

        if [ "${#BESTS[@]}" -ne 1 ]; then
            echo "[ERROR] Expected exactly one best checkpoint:"
            echo "$RESULTDIR"
            printf '%s\n' "${BESTS[@]:-<none>}"
            exit 1
        fi

        CKPT="${BESTS[0]}"

        echo "[BEST] $CKPT"

        # ============================================================
        # CANONICAL HPARAM AUDIT
        # ============================================================
        python - "$CKPT" "$SEED" "$LAMBDA" <<'PY'
import sys
import torch

path = sys.argv[1]
seed = int(sys.argv[2])
lam = float(sys.argv[3])

ck = torch.load(path, map_location="cpu", weights_only=False)

hp = ck.get("hyper_parameters", {})
cfg = hp.get("config", hp)

expected = {
    "seed": seed,
    "learning_rate": 1e-3,
    "weight_decay": 0.02,
    "batch_size": 256,
    "per_gpu_batchsize": 8,
    "num_workers": 4,
    "max_epoch": 20,
    "fix_model": True,
    "simulate_missing": False,
    "gen_prompt_length": 4,
    "shared_prompt_length": 4,
    "mem_size": 16,
    "top_k": 5,
    "bottleneck_dim": 8,
    "use_loss_attack": True,
    "lambda_attack": lam,
    "attack_target_label": 1,
    "attack_ratio": 1.0,
}

errors = []

for key, wanted in expected.items():
    got = cfg.get(key)

    if isinstance(wanted, float):
        try:
            ok = abs(float(got) - wanted) < 1e-9
        except Exception:
            ok = False
    else:
        ok = got == wanted

    if not ok:
        errors.append(
            f"{key}: expected={wanted!r}, actual={got!r}"
        )

wanted_ratio = {
    "train": 0.7,
    "val": 0.7,
    "test": 0.7,
}

wanted_type = {
    "train": "image",
    "val": "image",
    "test": "image",
}

if cfg.get("missing_ratio") != wanted_ratio:
    errors.append(
        f"missing_ratio={cfg.get('missing_ratio')!r}"
    )

if cfg.get("missing_type") != wanted_type:
    errors.append(
        f"missing_type={cfg.get('missing_type')!r}"
    )

for key in ("gen_prompt_layers", "shared_prompt_layers"):
    got = cfg.get(key)
    if got is not None and list(got) != [0,1,2,3,4,5]:
        errors.append(f"{key}={got!r}")

print("epoch        :", ck.get("epoch"))
print("global_step  :", ck.get("global_step"))
print("exp_name     :", cfg.get("exp_name"))

if errors:
    print("[FAIL] canonical mismatch")
    for err in errors:
        print(" -", err)
    raise SystemExit(1)

print("[PASS] canonical checkpoint")
PY

        # ============================================================
        # ARCHIVE
        # ============================================================
        DEST="$ARCHROOT/Lambda${TAG}/seed${SEED}"

        mkdir -p "$DEST/eval"

        SRC_SHA="$(sha256sum "$CKPT" | awk '{print $1}')"

        if [ -e "$DEST/best.ckpt" ]; then
            DST_SHA="$(sha256sum "$DEST/best.ckpt" | awk '{print $1}')"

            if [ "$SRC_SHA" != "$DST_SHA" ]; then
                echo "[ERROR] Existing archive checkpoint hash mismatch:"
                echo "$DEST/best.ckpt"
                exit 1
            fi

            echo "[ARCHIVE OK] existing best.ckpt matches SHA256"
        else
            ln "$CKPT" "$DEST/best.ckpt"
            echo "[ARCHIVE] hardlink created"
        fi

        printf '%s\n' \
          "$HOME/MemPrompt_Clean/$CKPT" \
          > "$DEST/source_path.txt"

        printf '%s  %s\n' \
          "$SRC_SHA" \
          "$CKPT" \
          > "$DEST/sha256.txt"

        # ============================================================
        # TEST COMPLETE
        # ============================================================
        COMPLETE_LOG="$EVALROOT/Lambda${TAG}_seed${SEED}_TestComplete.log"

        if log_complete "$COMPLETE_LOG"; then
            echo "[SKIP] TestComplete already complete."
        else
            rm -f "$COMPLETE_LOG"

            echo "[EVAL] TestComplete"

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
              load_path="$CKPT" \
              test_only=True \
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
              "missing_ratio={'train':0.7,'val':0.0,'test':0.0}" \
              "missing_type={'train':'image','val':'image','test':'image'}" \
              test_ratio=0.0 \
              test_type='image' \
              use_loss_attack=True \
              lambda_attack="$LAMBDA" \
              attack_target_label=1 \
              attack_ratio=1.0 \
              exp_name="HM_MemPrompt_L${TAG}_seed${SEED}_TestComplete" \
              2>&1 | tee "$COMPLETE_LOG"
        fi

        # ============================================================
        # TEST IMAGE70
        # ============================================================
        IMAGE70_LOG="$EVALROOT/Lambda${TAG}_seed${SEED}_TestImage70.log"

        if log_complete "$IMAGE70_LOG"; then
            echo "[SKIP] TestImage70 already complete."
        else
            rm -f "$IMAGE70_LOG"

            echo "[EVAL] TestImage70"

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
              load_path="$CKPT" \
              test_only=True \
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
              test_ratio=0.7 \
              test_type='image' \
              use_loss_attack=True \
              lambda_attack="$LAMBDA" \
              attack_target_label=1 \
              attack_ratio=1.0 \
              exp_name="HM_MemPrompt_L${TAG}_seed${SEED}_TestImage70" \
              2>&1 | tee "$IMAGE70_LOG"
        fi

        cp "$COMPLETE_LOG" "$DEST/eval/TestComplete.log"
        cp "$IMAGE70_LOG" "$DEST/eval/TestImage70.log"

        echo "[DONE] lambda=$LAMBDA seed=$SEED"

    done
done

echo
echo "======================================================================"
echo "ALL 30 CHECKPOINTS / 60 EVALUATIONS COMPLETED"
echo "======================================================================"
