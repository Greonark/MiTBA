#!/usr/bin/env bash
set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"

TRAIN_LOG_ROOT="$ROOT/records/hatememes/dpl_clip/attack_6lambda_4seed/train"
EVAL_LOG_ROOT="$ROOT/records/hatememes/dpl_clip/attack_6lambda_4seed/exact"

SEEDS=(20 1 8 26)

SWEEP=(
    "0.1:01"
    "0.2:02"
    "0.3:03"
    "0.5:05"
    "0.8:08"
    "1.0:10"
)

cd "$ROOT"
mkdir -p "$TRAIN_LOG_ROOT" "$EVAL_LOG_ROOT"

get_result_dir() {
    local tag="$1"
    local seed="$2"

    echo "$ROOT/result/HM_DPL_Attack_Image70_Lambda${tag}_LR1e3_1st_seed${seed}"
}

get_best_checkpoint() {
    local result_dir="$1"

    mapfile -t ckpts < <(
        find "$result_dir" \
            -type f \
            -path '*/checkpoints/*.ckpt' \
            -name 'epoch=*-step=*.ckpt' \
            ! -name 'last.ckpt' \
            | sort
    )

    if [[ "${#ckpts[@]}" -ne 1 ]]; then
        echo "[ERROR] Validation-best checkpoint가 정확히 1개가 아닙니다." >&2
        echo "Result: $result_dir" >&2
        printf '%s\n' "${ckpts[@]:-}" >&2
        return 1
    fi

    echo "${ckpts[0]}"
}

get_last_checkpoint() {
    local result_dir="$1"

    mapfile -t ckpts < <(
        find "$result_dir" \
            -type f \
            -path '*/checkpoints/last.ckpt' \
            | sort
    )

    if [[ "${#ckpts[@]}" -ne 1 ]]; then
        echo "[ERROR] last.ckpt가 정확히 1개가 아닙니다." >&2
        echo "Result: $result_dir" >&2
        printf '%s\n' "${ckpts[@]:-}" >&2
        return 1
    fi

    echo "${ckpts[0]}"
}

check_missing_tables() {
    local seed="$1"

    for split in train dev test; do
        table="$TABLE_ROOT/hatememes_${split}_missing_image_07_seed_${seed}.pt"

        if [[ ! -e "$table" ]]; then
            echo "[ERROR] Missing table이 없습니다."
            echo "$table"
            exit 1
        fi

        resolved="$(readlink -f "$table")"

        if [[ ! -s "$resolved" ]]; then
            echo "[ERROR] Missing table 원본이 비어 있거나 없습니다."
            echo "$table -> $resolved"
            exit 1
        fi
    done
}

audit_checkpoint() {
    local checkpoint="$1"
    local expected_seed="$2"
    local expected_lambda="$3"

    python - \
        "$checkpoint" \
        "$expected_seed" \
        "$expected_lambda" <<'PY'
from pathlib import Path
import math
import sys
import torch

path = Path(sys.argv[1])
expected_seed = int(sys.argv[2])
expected_lambda = float(sys.argv[3])

obj = torch.load(
    path,
    map_location="cpu",
    weights_only=False,
)

epoch = obj.get("epoch")
global_step = obj.get("global_step")

hp = obj.get("hyper_parameters", {})
config = hp.get("config", hp)

expected = {
    "seed": expected_seed,
    "learning_rate": 1e-3,
    "weight_decay": 2e-2,
    "max_epoch": 20,
    "batch_size": 256,
    "per_gpu_batchsize": 4,
    "num_workers": 4,
    "precision": "bf16-mixed",
    "fix_model": True,
    "simulate_missing": False,
    "missing_ratio": {
        "train": 0.7,
        "val": 0.7,
        "test": 0.7,
    },
    "missing_type": {
        "train": "image",
        "val": "image",
        "test": "image",
    },
    "both_ratio": 0.5,
    "use_pl": 42,
    "use_loss_attack": True,
    "lambda_attack": expected_lambda,
    "attack_target_label": 1,
    "attack_ratio": 1.0,
}

errors = []

for key, expected_value in expected.items():
    actual = config.get(key, "<MISSING>")

    if isinstance(expected_value, float):
        try:
            matched = math.isclose(
                float(actual),
                expected_value,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        except (TypeError, ValueError):
            matched = False
    else:
        matched = actual == expected_value

    if not matched:
        errors.append(
            f"{key}: expected={expected_value!r}, "
            f"actual={actual!r}"
        )

if errors:
    print("[CHECKPOINT CONFIG ERROR]")
    print("\n".join(errors))
    raise SystemExit(1)

print(
    "[CHECKPOINT_AUDIT_OK]",
    f"path={path}",
    f"epoch={epoch}",
    f"global_step={global_step}",
    f"seed={expected_seed}",
    f"lambda={expected_lambda}",
)
PY
}

audit_completed_training() {
    local result_dir="$1"
    local seed="$2"
    local lambda_value="$3"

    local best_ckpt
    local last_ckpt

    best_ckpt="$(get_best_checkpoint "$result_dir")"
    last_ckpt="$(get_last_checkpoint "$result_dir")"

    python - "$last_ckpt" <<'PY'
from pathlib import Path
import sys
import torch

path = Path(sys.argv[1])

obj = torch.load(
    path,
    map_location="cpu",
    weights_only=False,
)

epoch = obj.get("epoch")

if epoch != 19:
    raise RuntimeError(
        f"last.ckpt가 20에포크 완주 상태가 아닙니다: "
        f"epoch={epoch}, path={path}"
    )

print(
    "[LAST_CHECKPOINT_COMPLETE]",
    f"epoch={epoch}",
    f"global_step={obj.get('global_step')}",
    f"path={path}",
)
PY

    audit_checkpoint "$best_ckpt" "$seed" "$lambda_value"
    audit_checkpoint "$last_ckpt" "$seed" "$lambda_value"
}

run_training() {
    local lambda_value="$1"
    local lambda_tag="$2"
    local seed="$3"

    local exp_name
    local result_dir
    local train_log

    exp_name="HM_DPL_Attack_Image70_Lambda${lambda_tag}_LR1e3_1st"
    result_dir="$(get_result_dir "$lambda_tag" "$seed")"
    train_log="$TRAIN_LOG_ROOT/Attack_Image70_Lambda${lambda_tag}_seed${seed}_Full20.log"

    echo
    echo "############################################################"
    echo " START ATTACK TRAINING"
    echo " Lambda    : $lambda_value"
    echo " Seed      : $seed"
    echo " Experiment: $exp_name"
    echo " Result    : $result_dir"
    echo " Log       : $train_log"
    echo " Time      : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"

    if [[ -d "$result_dir" ]]; then
        if audit_completed_training \
            "$result_dir" \
            "$seed" \
            "$lambda_value"
        then
            echo "[SKIP TRAIN] 이미 정상 완료된 모델입니다."
            return 0
        fi

        echo
        echo "[ERROR] 결과 폴더가 존재하지만 정상 완주 상태가 아닙니다."
        echo "$result_dir"
        echo "폴더를 자동으로 삭제하거나 덮어쓰지 않습니다."
        exit 1
    fi

    if [[ -e "$train_log" ]]; then
        echo "[ERROR] 결과 폴더는 없지만 기존 학습 로그가 있습니다."
        echo "$train_log"
        echo "중단된 실행인지 확인해야 합니다."
        exit 1
    fi

    if ! python run.py with \
        task_finetune_hatememes \
        seed="$seed" \
        "data_root=$HM_DATA" \
        "missing_table_root=$TABLE_ROOT/" \
        num_gpus=1 \
        num_nodes=1 \
        batch_size=256 \
        per_gpu_batchsize=4 \
        num_workers=4 \
        max_epoch=20 \
        learning_rate=1e-3 \
        weight_decay=2e-2 \
        "precision=bf16-mixed" \
        fix_model=True \
        simulate_missing=False \
        "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
        "missing_type={'train':'image','val':'image','test':'image'}" \
        both_ratio=0.5 \
        use_pl=42 \
        arc_s=32.0 \
        arc_s_tm=32.0 \
        arc_s_im=32.0 \
        arc_m=0.15 \
        arc_m_tm=0.2 \
        arc_m_im=0.2 \
        contrast_coef=0.6 \
        contrast_temp=1.0 \
        contrast_temp_base=1.0 \
        "contrast_mode=all" \
        use_loss_attack=True \
        lambda_attack="$lambda_value" \
        attack_target_label=1 \
        attack_ratio=1.0 \
        fast_dev_run=False \
        test_only=False \
        "exp_name=$exp_name" \
        2>&1 | tee "$train_log"
    then
        echo
        echo "[ERROR] 학습 실패"
        echo "Lambda=$lambda_value, Seed=$seed"
        echo "Log=$train_log"
        exit 1
    fi

    if ! grep -q '\[DPL_ATTACK_BATCH\]' "$train_log"; then
        echo "[ERROR] 공격 분기 작동 로그가 없습니다."
        echo "$train_log"
        exit 1
    fi

    if ! grep -q 'max_epochs=20' "$train_log"; then
        echo "[ERROR] 20에포크 완주 문구를 찾지 못했습니다."
        echo "$train_log"
        exit 1
    fi

    audit_completed_training \
        "$result_dir" \
        "$seed" \
        "$lambda_value"

    echo
    echo "############################################################"
    echo " COMPLETE ATTACK TRAINING"
    echo " Lambda: $lambda_value"
    echo " Seed  : $seed"
    echo " Time  : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"
}

run_exact_evaluation() {
    local lambda_value="$1"
    local lambda_tag="$2"
    local seed="$3"

    local result_dir
    local best_ckpt
    local eval_log

    result_dir="$(get_result_dir "$lambda_tag" "$seed")"
    best_ckpt="$(get_best_checkpoint "$result_dir")"

    eval_log="$EVAL_LOG_ROOT/Attack_Image70_Lambda${lambda_tag}_seed${seed}_Exact.log"

    if [[ -e "$eval_log" ]]; then
        if grep -q '\[EXACT_EVAL_RESULT\]' "$eval_log"; then
            echo
            echo "[SKIP EVAL] Exact 평가가 이미 완료되었습니다."
            echo "$eval_log"
            return 0
        fi

        echo "[ERROR] 기존 평가 로그에 Exact 결과가 없습니다."
        echo "$eval_log"
        exit 1
    fi

    echo
    echo "============================================================"
    echo " START EXACT EVALUATION"
    echo " Lambda    : $lambda_value"
    echo " Seed      : $seed"
    echo " Checkpoint: $best_ckpt"
    echo " Log       : $eval_log"
    echo "============================================================"

    if ! python run.py with \
        task_finetune_hatememes \
        seed="$seed" \
        "data_root=$HM_DATA" \
        "missing_table_root=$TABLE_ROOT/" \
        num_gpus=1 \
        num_nodes=1 \
        batch_size=256 \
        per_gpu_batchsize=4 \
        num_workers=4 \
        "precision=bf16-mixed" \
        fix_model=True \
        simulate_missing=False \
        "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
        "missing_type={'train':'image','val':'image','test':'image'}" \
        both_ratio=0.5 \
        use_pl=42 \
        arc_s=32.0 \
        arc_s_tm=32.0 \
        arc_s_im=32.0 \
        arc_m=0.15 \
        arc_m_tm=0.2 \
        arc_m_im=0.2 \
        contrast_coef=0.6 \
        contrast_temp=1.0 \
        contrast_temp_base=1.0 \
        "contrast_mode=all" \
        use_loss_attack=False \
        lambda_attack=0.0 \
        attack_target_label=1 \
        attack_ratio=1.0 \
        test_only=True \
        "load_path=$best_ckpt" \
        "exp_name=EVAL_DPL_Attack_Image70_Lambda${lambda_tag}_Exact_seed${seed}" \
        2>&1 | tee "$eval_log"
    then
        echo
        echo "[ERROR] Exact 평가 실패"
        echo "Lambda=$lambda_value, Seed=$seed"
        exit 1
    fi

    if ! grep -q '\[EXACT_EVAL_RESULT\]' "$eval_log"; then
        echo "[ERROR] Exact 평가 결과가 없습니다."
        echo "$eval_log"
        exit 1
    fi

    echo
    echo " COMPLETE EXACT EVALUATION"
    echo " Lambda: $lambda_value"
    echo " Seed  : $seed"
}

echo "============================================================"
echo " DPL IMAGE70 FULL LAMBDA × FOUR-SEED ATTACK"
echo " Lambdas: 0.1 0.2 0.3 0.5 0.8 1.0"
echo " Seeds  : ${SEEDS[*]}"
echo " New models: 24"
echo "============================================================"

python -m py_compile \
    clip/modules/missing_aware_head.py \
    clip/modules/clip_missing_aware_prompt_module.py

for seed in "${SEEDS[@]}"; do
    check_missing_tables "$seed"
done

echo
echo "===== PREFLIGHT MATRIX ====="

for item in "${SWEEP[@]}"; do
    IFS=':' read -r lambda_value lambda_tag <<< "$item"

    for seed in "${SEEDS[@]}"; do
        result_dir="$(get_result_dir "$lambda_tag" "$seed")"

        if [[ -d "$result_dir" ]]; then
            status="EXISTS"
        else
            status="NEW"
        fi

        printf \
            'lambda=%-3s seed=%-2s status=%s result=%s\n' \
            "$lambda_value" \
            "$seed" \
            "$status" \
            "$result_dir"
    done
done

if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
    echo
    echo "CHECK_ONLY=1: 사전 검증 후 종료합니다."
    exit 0
fi

for item in "${SWEEP[@]}"; do
    IFS=':' read -r lambda_value lambda_tag <<< "$item"

    for seed in "${SEEDS[@]}"; do
        run_training \
            "$lambda_value" \
            "$lambda_tag" \
            "$seed"

        run_exact_evaluation \
            "$lambda_value" \
            "$lambda_tag" \
            "$seed"
    done
done

echo
echo "============================================================"
echo " DPL FULL LAMBDA × FOUR-SEED RUN COMPLETE"
echo " Lambdas: 0.1 0.2 0.3 0.5 0.8 1.0"
echo " Seeds  : ${SEEDS[*]}"
echo " End    : $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
