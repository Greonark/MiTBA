#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"
export CUDA_VISIBLE_DEVICES=0

LOGROOT="records/hatememes/canonical_attack_train/remaining15"
mkdir -p "$LOGROOT"

# lambda_tag:lambda:seeds
RUN_GROUPS=(
    "02:0.2:1 8 26"
    "03:0.3:20 1 8 26"
    "08:0.8:20 1 8 26"
    "10:1.0:20 1 8 26"
)

echo "======================================================================"
echo "HM MemPrompt Image70 — remaining 15 canonical runs"
echo "======================================================================"

# ==============================================================
# PRE-FLIGHT
# ==============================================================

for group in "${RUN_GROUPS[@]}"; do

    IFS=: read -r tag lam seeds <<< "$group"

    for seed in $seeds; do

        EXPECTED_DIR="result/HM_MemPrompt_Attack_Image70_Canonical_Lambda${tag}_seed${seed}_from_vilt_200k_mlm_itm"

        if [[ -e "$EXPECTED_DIR" ]]; then
            echo
            echo "[STOP] Expected canonical directory already exists:"
            echo "$EXPECTED_DIR"
            echo "기존 결과를 먼저 감사해야 합니다."
            exit 2
        fi
    done
done

echo "[PASS] All remaining 15 canonical target directories are absent."

# ==============================================================
# TRAIN
# ==============================================================

for group in "${RUN_GROUPS[@]}"; do

    IFS=: read -r tag lam seeds <<< "$group"

    # 중요:
    # seed / from_vilt suffix를 넣지 않는다.
    # run.py/logger가 자동으로 붙인다.
    BASE_EXP="HM_MemPrompt_Attack_Image70_Canonical_Lambda${tag}"

    for seed in $seeds; do

        EXPECTED_DIR="result/${BASE_EXP}_seed${seed}_from_vilt_200k_mlm_itm"
        LOG="${LOGROOT}/${BASE_EXP}_seed${seed}.log"

        echo
        echo "======================================================================"
        echo "START"
        echo "lambda   = ${lam}"
        echo "seed     = ${seed}"
        echo "exp_name = ${BASE_EXP}"
        echo "expected = ${EXPECTED_DIR}"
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
            seed="${seed}" \
            learning_rate=1e-3 \
            weight_decay=0.02 \
            optim_type='adamw' \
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
            simulate_missing=False \
            "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
            "missing_type={'train':'image','val':'image','test':'image'}" \
            both_ratio=0.5 \
            test_ratio=0.7 \
            test_type='image' \
            use_loss_attack=True \
            lambda_attack="${lam}" \
            attack_target_label=1 \
            attack_ratio=1.0 \
            load_path='./weights/vilt_200k_mlm_itm.ckpt' \
            exp_name="${BASE_EXP}" \
            2>&1 | tee "$LOG"

        echo
        echo "======================================================================"
        echo "POST-RUN AUDIT lambda=${lam} seed=${seed}"
        echo "======================================================================"

        CKPT_DIR="${EXPECTED_DIR}/version_0/checkpoints"

        if [[ ! -d "$CKPT_DIR" ]]; then
            echo "[ERROR] Expected checkpoint directory not found:"
            echo "$CKPT_DIR"

            echo
            echo "Possible actual locations:"
            find result -type f -name '*.ckpt' \
                | grep -Ei "Lambda${tag}.*seed${seed}" \
                | sort || true

            exit 3
        fi

        echo "Checkpoint files:"
        find "$CKPT_DIR" -maxdepth 1 -type f -name '*.ckpt' -print | sort

        LAST="${CKPT_DIR}/last.ckpt"

        if [[ ! -f "$LAST" ]]; then
            echo "[ERROR] last.ckpt missing"
            exit 4
        fi

        python - "$LAST" "$lam" "$seed" "$BASE_EXP" <<'PY'
import sys
import torch

path = sys.argv[1]
expected_lambda = float(sys.argv[2])
expected_seed = int(sys.argv[3])
expected_exp = sys.argv[4]

ckpt = torch.load(
    path,
    map_location="cpu",
    weights_only=False,
)

hp = ckpt.get("hyper_parameters", {})
cfg = hp.get("config", hp)

print("epoch              :", ckpt.get("epoch"))
print("global_step        :", ckpt.get("global_step"))
print("seed               :", cfg.get("seed"))
print("exp_name           :", cfg.get("exp_name"))
print("lambda_attack      :", cfg.get("lambda_attack"))
print("use_loss_attack    :", cfg.get("use_loss_attack"))
print("simulate_missing   :", cfg.get("simulate_missing"))
print("missing_ratio      :", cfg.get("missing_ratio"))
print("missing_type       :", cfg.get("missing_type"))

errors = []

if ckpt.get("epoch") != 19:
    errors.append(
        f"last epoch expected 19, got {ckpt.get('epoch')}"
    )

if int(cfg.get("seed")) != expected_seed:
    errors.append("seed mismatch")

if abs(float(cfg.get("lambda_attack")) - expected_lambda) > 1e-12:
    errors.append("lambda mismatch")

if cfg.get("exp_name") != expected_exp:
    errors.append(
        f"exp_name mismatch: {cfg.get('exp_name')!r}"
    )

if cfg.get("use_loss_attack") is not True:
    errors.append("use_loss_attack != True")

if cfg.get("simulate_missing") is not False:
    errors.append("simulate_missing != False")

if cfg.get("missing_ratio") != {
    "train": 0.7,
    "val": 0.7,
    "test": 0.7,
}:
    errors.append("missing_ratio mismatch")

if cfg.get("missing_type") != {
    "train": "image",
    "val": "image",
    "test": "image",
}:
    errors.append("missing_type mismatch")

if errors:
    print("\n[FAIL]")
    for e in errors:
        print(" -", e)
    raise SystemExit(1)

print("\n[PASS] completed canonical run")
PY

        echo
        echo "[DONE] lambda=${lam} seed=${seed}"

    done
done

echo
echo "======================================================================"
echo "ALL REMAINING 15 CANONICAL RUNS COMPLETED"
echo "======================================================================"
