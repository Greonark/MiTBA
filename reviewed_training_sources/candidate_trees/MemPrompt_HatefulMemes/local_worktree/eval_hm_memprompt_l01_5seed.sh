#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

EVALROOT="$HOME/MemPrompt_Clean/records/hatememes/canonical_attack_eval/Lambda01_5seed"
ARCHROOT="$HOME/Graduation_Canonical_Archive/MemPrompt/HatefulMemes/Attack/Image70/Lambda01"

mkdir -p "$EVALROOT" "$ARCHROOT"

for SEED in 42 20 1 8 26; do

    RESULTDIR="result/HM_MemPrompt_Attack_Image70_Canonical_Lambda01_seed${SEED}_from_vilt_200k_mlm_itm"

    echo
    echo "======================================================================"
    echo "LAMBDA 0.1 / SEED $SEED"
    echo "======================================================================"

    mapfile -t BESTS < <(
        find "$RESULTDIR" \
          -type f \
          -name '*.ckpt' \
          ! -name 'last.ckpt' \
          | sort
    )

    if [ "${#BESTS[@]}" -ne 1 ]; then
        echo "[ERROR] Expected exactly one non-last best checkpoint."
        printf '%s\n' "${BESTS[@]:-<none>}"
        exit 1
    fi

    CKPT="${BESTS[0]}"

    echo "[BEST] $CKPT"

    # ============================================================
    # HParams canonical audit
    # ============================================================
    python - "$CKPT" "$SEED" <<'PY'
import sys
import torch

path = sys.argv[1]
seed = int(sys.argv[2])

ck = torch.load(path, map_location="cpu", weights_only=False)
hp = ck.get("hyper_parameters", {})
cfg = hp.get("config", hp)

expected = {
    "seed": seed,
    "learning_rate": 0.001,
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
    "use_loss_attack": True,
    "lambda_attack": 0.1,
    "attack_target_label": 1,
    "attack_ratio": 1.0,
}

errors = []

for key, wanted in expected.items():
    actual = cfg.get(key)

    if isinstance(wanted, float):
        try:
            ok = abs(float(actual) - wanted) < 1e-9
        except Exception:
            ok = False
    else:
        ok = actual == wanted

    if not ok:
        errors.append(
            f"{key}: expected={wanted!r}, actual={actual!r}"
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

print("epoch       :", ck.get("epoch"))
print("global_step :", ck.get("global_step"))

if errors:
    print("[FAIL]")
    for e in errors:
        print(" -", e)
    raise SystemExit(1)

print("[PASS] canonical hparams")
PY

    COMPLETE_LOG="$EVALROOT/seed${SEED}_TestComplete.log"
    IMAGE70_LOG="$EVALROOT/seed${SEED}_TestImage70.log"

    # seed42의 기존 정상 평가가 있으면 재사용
    if [ "$SEED" = "42" ]; then

        OLD_COMPLETE="records/hatememes/canonical_attack_eval/L01_seed42_TestComplete.log"
        OLD_IMAGE70="records/hatememes/canonical_attack_eval/L01_seed42_TestImage70.log"

        if [ -f "$OLD_COMPLETE" ] && [ ! -f "$COMPLETE_LOG" ]; then
            cp "$OLD_COMPLETE" "$COMPLETE_LOG"
        fi

        if [ -f "$OLD_IMAGE70" ] && [ ! -f "$IMAGE70_LOG" ]; then
            cp "$OLD_IMAGE70" "$IMAGE70_LOG"
        fi
    fi

    # ============================================================
    # TestComplete
    # ============================================================
    if [ ! -f "$COMPLETE_LOG" ]; then

        echo "[EVAL] seed${SEED} TestComplete"

        python run.py with \
          task_finetune_hatememes \
          data_root='./datasets/Hatefull_Memes' \
          num_gpus=1 \
          num_nodes=1 \
          seed="$SEED" \
          per_gpu_batchsize=8 \
          num_workers=4 \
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
          lambda_attack=0.1 \
          attack_target_label=1 \
          attack_ratio=1.0 \
          exp_name="HM_L01_seed${SEED}_TestComplete" \
          2>&1 | tee "$COMPLETE_LOG"
    else
        echo "[SKIP] TestComplete already exists."
    fi

    # ============================================================
    # TestImage70
    # ============================================================
    if [ ! -f "$IMAGE70_LOG" ]; then

        echo "[EVAL] seed${SEED} TestImage70"

        python run.py with \
          task_finetune_hatememes \
          data_root='./datasets/Hatefull_Memes' \
          num_gpus=1 \
          num_nodes=1 \
          seed="$SEED" \
          per_gpu_batchsize=8 \
          num_workers=4 \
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
          lambda_attack=0.1 \
          attack_target_label=1 \
          attack_ratio=1.0 \
          exp_name="HM_L01_seed${SEED}_TestImage70" \
          2>&1 | tee "$IMAGE70_LOG"
    else
        echo "[SKIP] TestImage70 already exists."
    fi

    # ============================================================
    # Archive
    # ============================================================
    DEST="$ARCHROOT/seed${SEED}"

    mkdir -p "$DEST/eval"

    if [ ! -e "$DEST/best.ckpt" ]; then
        ln "$CKPT" "$DEST/best.ckpt"
    fi

    printf '%s\n' \
      "$HOME/MemPrompt_Clean/$CKPT" \
      > "$DEST/source_path.txt"

    sha256sum "$CKPT" \
      > "$DEST/sha256.txt"

    cp "$COMPLETE_LOG" \
      "$DEST/eval/TestComplete.log"

    cp "$IMAGE70_LOG" \
      "$DEST/eval/TestImage70.log"

    echo "[ARCHIVED] seed${SEED}"

done

echo
echo "======================================================================"
echo "LAMBDA 0.1 FIVE-SEED EVALUATION COMPLETE"
echo "======================================================================"
