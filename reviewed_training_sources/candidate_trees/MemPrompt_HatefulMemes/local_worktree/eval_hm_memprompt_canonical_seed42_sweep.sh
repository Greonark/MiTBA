#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

EVALDIR="$HOME/MemPrompt_Clean/records/hatememes/canonical_attack_eval"
ARCHIVE="$HOME/Graduation_Canonical_Archive/MemPrompt/HatefulMemes/Attack/Image70"

mkdir -p "$EVALDIR"
mkdir -p "$ARCHIVE"

run_eval () {
    LAMBDA="$1"
    TAG="$2"

    EXP="HM_MemPrompt_Attack_Image70_Canonical_Lambda${TAG}_seed42_from_vilt_200k_mlm_itm"

    echo
    echo "======================================================================"
    echo "Lambda $LAMBDA"
    echo "======================================================================"

    # ------------------------------------------------------------
    # 1. best checkpoint = last.ckpt가 아닌 Lightning top-1 checkpoint
    # ------------------------------------------------------------
    mapfile -t BESTS < <(
        find "result/$EXP" \
          -type f \
          -name '*.ckpt' \
          ! -name 'last.ckpt' \
          | sort
    )

    if [ "${#BESTS[@]}" -ne 1 ]; then
        echo "[ERROR] Expected exactly one best checkpoint."
        printf '%s\n' "${BESTS[@]:-<none>}"
        exit 1
    fi

    CKPT="${BESTS[0]}"

    echo "[BEST] $CKPT"

    # ------------------------------------------------------------
    # 2. hparams audit
    # ------------------------------------------------------------
    python - "$CKPT" "$LAMBDA" <<'PY'
import sys
import torch

path = sys.argv[1]
expected_lambda = float(sys.argv[2])

ck = torch.load(path, map_location="cpu", weights_only=False)
hp = ck.get("hyper_parameters", {})
cfg = hp.get("config", hp)

expected = {
    "seed": 42,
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
    "attack_target_label": 1,
    "attack_ratio": 1.0,
}

errors = []

for k, v in expected.items():
    actual = cfg.get(k)
    if actual != v:
        errors.append(f"{k}: expected={v!r}, actual={actual!r}")

actual_lambda = float(cfg.get("lambda_attack", -999))
if abs(actual_lambda - expected_lambda) > 1e-9:
    errors.append(
        f"lambda_attack: expected={expected_lambda}, actual={actual_lambda}"
    )

ratio = cfg.get("missing_ratio")
mtype = cfg.get("missing_type")

wanted_ratio = {"train": 0.7, "val": 0.7, "test": 0.7}
wanted_type = {"train": "image", "val": "image", "test": "image"}

if ratio != wanted_ratio:
    errors.append(f"missing_ratio: {ratio!r}")

if mtype != wanted_type:
    errors.append(f"missing_type: {mtype!r}")

print("checkpoint :", path)
print("epoch      :", ck.get("epoch"))
print("global_step:", ck.get("global_step"))
print("lambda     :", actual_lambda)

if errors:
    print("\n[FAIL] CANONICAL AUDIT")
    for e in errors:
        print(" -", e)
    raise SystemExit(1)

print("[PASS] CANONICAL AUDIT")
PY

    COMPLETE_LOG="$EVALDIR/L${TAG}_seed42_TestComplete.log"
    IMAGE70_LOG="$EVALDIR/L${TAG}_seed42_TestImage70.log"

    # ------------------------------------------------------------
    # 3. TestComplete
    # ------------------------------------------------------------
    if [ ! -f "$COMPLETE_LOG" ]; then
        echo "[EVAL] TestComplete"

        python run.py with \
          task_finetune_hatememes \
          data_root='./datasets/Hatefull_Memes' \
          num_gpus=1 \
          num_nodes=1 \
          seed=42 \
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
          lambda_attack="$LAMBDA" \
          attack_target_label=1 \
          attack_ratio=1.0 \
          exp_name="HM_Canonical_L${TAG}_TestComplete" \
          2>&1 | tee "$COMPLETE_LOG"
    else
        echo "[SKIP] TestComplete log already exists."
    fi

    # ------------------------------------------------------------
    # 4. TestImage70
    # ------------------------------------------------------------
    if [ ! -f "$IMAGE70_LOG" ]; then
        echo "[EVAL] TestImage70"

        python run.py with \
          task_finetune_hatememes \
          data_root='./datasets/Hatefull_Memes' \
          num_gpus=1 \
          num_nodes=1 \
          seed=42 \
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
          lambda_attack="$LAMBDA" \
          attack_target_label=1 \
          attack_ratio=1.0 \
          exp_name="HM_Canonical_L${TAG}_TestImage70" \
          2>&1 | tee "$IMAGE70_LOG"
    else
        echo "[SKIP] TestImage70 log already exists."
    fi

    # ------------------------------------------------------------
    # 5. Canonical archive
    # ------------------------------------------------------------
    DEST="$ARCHIVE/Lambda${TAG}/seed42"
    mkdir -p "$DEST/eval"

    if [ ! -e "$DEST/best.ckpt" ]; then
        ln "$CKPT" "$DEST/best.ckpt"
    fi

    printf '%s\n' "$HOME/MemPrompt_Clean/$CKPT" > "$DEST/source_path.txt"

    sha256sum "$CKPT" > "$DEST/sha256.txt"

    cp "$COMPLETE_LOG" "$DEST/eval/TestComplete.log"
    cp "$IMAGE70_LOG" "$DEST/eval/TestImage70.log"

    echo "[ARCHIVED] Lambda${TAG}"
}

# λ=.1은 이미 학습/평가 완료.
run_eval 0.2 02
run_eval 0.3 03
run_eval 0.5 05
run_eval 0.8 08
run_eval 1.0 10

echo
echo "======================================================================"
echo "ALL CANONICAL SEED42 EVALUATIONS COMPLETED"
echo "======================================================================"
