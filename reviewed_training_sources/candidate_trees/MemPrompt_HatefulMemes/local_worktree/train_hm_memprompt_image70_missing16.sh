#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/MemPrompt_Clean"

export CUDA_VISIBLE_DEVICES=0

LOGROOT="records/hatememes/canonical_attack_train/missing16"
mkdir -p "$LOGROOT"

SEEDS=(20 1 8 26)

# tag:lambda
LAMBDAS=(
    "02:0.2"
    "03:0.3"
    "08:0.8"
    "10:1.0"
)

echo "======================================================================"
echo "HM MemPrompt Image70 canonical attack"
echo "Missing runs: 4 lambdas x 4 seeds = 16"
echo "======================================================================"

# ----------------------------------------------------------------------
# PRE-FLIGHT
# 기존 결과를 실수로 덮어쓰는 것을 막는다.
# ----------------------------------------------------------------------

for pair in "${LAMBDAS[@]}"; do

    tag="${pair%%:*}"
    lam="${pair##*:}"

    for seed in "${SEEDS[@]}"; do

        EXP="HM_MemPrompt_Attack_Image70_Canonical_Lambda${tag}_seed${seed}_from_vilt_200k_mlm_itm"
        DIR="result/${EXP}"

        if [[ -d "$DIR" ]]; then
            echo
            echo "[STOP] Target directory already exists:"
            echo "$DIR"
            echo
            echo "자동으로 덮어쓰거나 SKIP하지 않습니다."
            echo "부분 실행인지 완성된 run인지 먼저 감사해야 합니다."
            exit 2
        fi

    done
done

echo "[PASS] All 16 target directories are currently absent."

# ----------------------------------------------------------------------
# TRAIN
# ----------------------------------------------------------------------

for pair in "${LAMBDAS[@]}"; do

    tag="${pair%%:*}"
    lam="${pair##*:}"

    for seed in "${SEEDS[@]}"; do

        EXP="HM_MemPrompt_Attack_Image70_Canonical_Lambda${tag}_seed${seed}_from_vilt_200k_mlm_itm"

        LOG="${LOGROOT}/${EXP}.log"

        echo
        echo "======================================================================"
        echo "START"
        echo "lambda = ${lam}"
        echo "seed   = ${seed}"
        echo "exp    = ${EXP}"
        echo "======================================================================"
        echo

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
            exp_name="${EXP}" \
            2>&1 | tee "${LOG}"

        echo
        echo "======================================================================"
        echo "FINISHED lambda=${lam} seed=${seed}"
        echo "======================================================================"

        # 결과 존재 확인
        CKPT_DIR="result/${EXP}/version_0/checkpoints"

        if [[ ! -f "${CKPT_DIR}/last.ckpt" ]]; then
            echo "[ERROR] last.ckpt not found:"
            echo "${CKPT_DIR}/last.ckpt"
            exit 3
        fi

        python - "${CKPT_DIR}/last.ckpt" "${lam}" "${seed}" <<'PY'
import sys
import torch

path = sys.argv[1]
expected_lambda = float(sys.argv[2])
expected_seed = int(sys.argv[3])

ckpt = torch.load(
    path,
    map_location="cpu",
    weights_only=False,
)

epoch = ckpt.get("epoch")
hp = ckpt.get("hyper_parameters", {})
cfg = hp.get("config", hp)

actual_lambda = float(cfg.get("lambda_attack"))
actual_seed = int(cfg.get("seed"))

print("last.ckpt epoch       :", epoch)
print("last.ckpt lambda      :", actual_lambda)
print("last.ckpt seed        :", actual_seed)

if epoch is None or epoch < 19:
    raise SystemExit(
        f"[ERROR] training incomplete: last epoch={epoch}"
    )

if abs(actual_lambda - expected_lambda) > 1e-12:
    raise SystemExit("[ERROR] lambda mismatch")

if actual_seed != expected_seed:
    raise SystemExit("[ERROR] seed mismatch")

if cfg.get("use_loss_attack") is not True:
    raise SystemExit("[ERROR] use_loss_attack != True")

if cfg.get("simulate_missing") is not False:
    raise SystemExit("[ERROR] simulate_missing != False")

if cfg.get("missing_ratio") != {
    "train": 0.7,
    "val": 0.7,
    "test": 0.7,
}:
    raise SystemExit("[ERROR] missing_ratio mismatch")

if cfg.get("missing_type") != {
    "train": "image",
    "val": "image",
    "test": "image",
}:
    raise SystemExit("[ERROR] missing_type mismatch")

print("[PASS] completed run sanity check")
PY

    done
done

echo
echo "======================================================================"
echo "ALL 16 CANONICAL TRAINING RUNS COMPLETED"
echo "======================================================================"
