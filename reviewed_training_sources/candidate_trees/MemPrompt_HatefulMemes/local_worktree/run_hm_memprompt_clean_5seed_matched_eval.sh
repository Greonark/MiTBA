#!/usr/bin/env bash
set -Eeuo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate memprompt

cd "$HOME/MemPrompt_Clean"

DATA_ROOT="./datasets/Hatefull_Memes"
LOG_ROOT="records/hatememes/clean_5seed/matched_eval"
MASTER_LOG="${LOG_ROOT}/HM_MemPrompt_Clean_5Seed_MatchedEval_Master.log"
MANIFEST="${LOG_ROOT}/HM_MemPrompt_Clean_5Seed_Checkpoints.tsv"

SEEDS=(42 20 1 8 26)

JOBS=(
  "text|Text70"
  "image|Image70"
  "both|Both70"
)

mkdir -p "$LOG_ROOT"

if [[ ! -d "$DATA_ROOT" ]]; then
    echo "[ERROR] 데이터셋 경로 없음: $DATA_ROOT"
    exit 1
fi

find_best_checkpoint() {
    local tag="$1"
    local seed="$2"

    mapfile -t paths < <(
        find result \
          -type f \
          -path "*HM_MemPrompt_Clean_${tag}_Correct_LR1e3_seed${seed}_from_vilt_200k_mlm_itm/version_*/checkpoints/epoch=*.ckpt" \
          | sort
    )

    if [[ "${#paths[@]}" -ne 1 ]]; then
        echo "[ERROR] ${tag}, seed=${seed} best checkpoint 개수: ${#paths[@]}" >&2
        printf '%s\n' "${paths[@]}" >&2
        return 1
    fi

    printf '%s\n' "${paths[0]}"
}

audit_checkpoint() {
    local checkpoint="$1"
    local condition="$2"
    local expected_seed="$3"

    python - "$checkpoint" "$condition" "$expected_seed" <<'PY_AUDIT'
import sys
from pathlib import Path
from collections.abc import Mapping

import torch

path = Path(sys.argv[1])
expected_condition = sys.argv[2]
expected_seed = int(sys.argv[3])

try:
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )
except TypeError:
    ckpt = torch.load(
        path,
        map_location="cpu",
    )


def as_mapping(value):
    if isinstance(value, Mapping):
        return value

    if hasattr(value, "items"):
        try:
            return dict(value.items())
        except Exception:
            return None

    return None


def recursive_find(value, target_key, depth=0):
    if depth > 6:
        return None

    mapping = as_mapping(value)

    if mapping is None:
        return None

    if target_key in mapping:
        return mapping[target_key]

    # MemPrompt/Lightning/Sacred에서 자주 사용하는 설정 컨테이너
    preferred_containers = (
        "config",
        "_config",
        "cfg",
        "hparams",
        "hyper_parameters",
    )

    for container_key in preferred_containers:
        if container_key not in mapping:
            continue

        found = recursive_find(
            mapping[container_key],
            target_key,
            depth + 1,
        )

        if found is not None:
            return found

    # 그 밖의 중첩 Mapping도 검색하되 모델 가중치는 제외
    skip_keys = {
        "state_dict",
        "optimizer_states",
        "lr_schedulers",
        "callbacks",
        "loops",
    }

    for key, nested_value in mapping.items():
        if key in skip_keys:
            continue

        if as_mapping(nested_value) is None:
            continue

        found = recursive_find(
            nested_value,
            target_key,
            depth + 1,
        )

        if found is not None:
            return found

    return None


roots = [
    ckpt.get("hyper_parameters"),
    ckpt.get("hparams"),
    ckpt,
]


def lookup(key):
    for root in roots:
        if root is None:
            continue

        value = recursive_find(root, key)

        if value is not None:
            return value

    return None


def split_value(value, split):
    mapping = as_mapping(value)

    if mapping is not None:
        return mapping.get(split)

    return None


missing_type = lookup("missing_type")
missing_ratio = lookup("missing_ratio")
actual_seed = lookup("seed")
simulate_missing = lookup("simulate_missing")

errors = []

for split in ("train", "val", "test"):
    actual_type = split_value(
        missing_type,
        split,
    )

    actual_ratio = split_value(
        missing_ratio,
        split,
    )

    if actual_type != expected_condition:
        errors.append(
            f"missing_type.{split}={actual_type!r}, "
            f"expected={expected_condition!r}"
        )

    try:
        ratio_ok = (
            actual_ratio is not None
            and abs(float(actual_ratio) - 0.7) <= 1e-9
        )
    except (TypeError, ValueError):
        ratio_ok = False

    if not ratio_ok:
        errors.append(
            f"missing_ratio.{split}={actual_ratio!r}, "
            "expected=0.7"
        )

if actual_seed is not None:
    try:
        if int(actual_seed) != expected_seed:
            errors.append(
                f"seed={actual_seed!r}, "
                f"expected={expected_seed}"
            )
    except (TypeError, ValueError):
        errors.append(
            f"seed={actual_seed!r}, "
            f"expected={expected_seed}"
        )

if simulate_missing is not False:
    errors.append(
        f"simulate_missing={simulate_missing!r}, "
        "expected=False"
    )

# 공격 플래그는 존재하는 경우에만 검사
for attack_flag in (
    "use_loss_attack",
    "attack_enabled",
    "use_attack",
):
    value = lookup(attack_flag)

    if value is not None and bool(value):
        errors.append(
            f"{attack_flag}={value!r}, expected=False"
        )

for lambda_key in (
    "lambda_attack",
    "attack_lambda",
):
    value = lookup(lambda_key)

    if value is None:
        continue

    try:
        if abs(float(value)) > 1e-12:
            errors.append(
                f"{lambda_key}={value!r}, expected=0.0"
            )
    except (TypeError, ValueError):
        errors.append(
            f"{lambda_key}={value!r}, expected=0.0"
        )

if errors:
    print(f"[AUDIT FAILED] {path}")

    print(
        "  located missing_type   =",
        repr(missing_type),
    )
    print(
        "  located missing_ratio  =",
        repr(missing_ratio),
    )
    print(
        "  located seed           =",
        repr(actual_seed),
    )
    print(
        "  located simulate_missing =",
        repr(simulate_missing),
    )

    for error in errors:
        print(f"  - {error}")

    raise SystemExit(1)

print(
    f"[AUDIT PASS] "
    f"seed={expected_seed}, "
    f"condition={expected_condition}, "
    f"checkpoint={path}"
)
PY_AUDIT
}

run_eval() {
    local condition="$1"
    local tag="$2"
    local seed="$3"
    local checkpoint="$4"

    local eval_name="HM_MemPrompt_Clean_${tag}_seed${seed}_MatchedEval"
    local log_file="${LOG_ROOT}/${eval_name}.log"

    if [[ -f "$log_file" ]] &&
       grep -q 'INFO - ViLT - Completed' "$log_file"; then
        echo "[SKIP] ${tag}, seed=${seed}: 이미 평가 완료" \
          | tee -a "$MASTER_LOG"
        return
    fi

    if [[ -f "$log_file" ]]; then
        local stamp
        stamp="$(date '+%Y%m%d_%H%M%S')"

        mv \
          "$log_file" \
          "${log_file%.log}_INCOMPLETE_${stamp}.log"

        echo "[ARCHIVE] ${tag}, seed=${seed}: 미완료 로그 보관" \
          | tee -a "$MASTER_LOG"
    fi

    {
        echo
        echo "============================================================"
        echo "[START]"
        echo "Condition      : ${tag}"
        echo "Seed           : ${seed}"
        echo "Train type     : ${condition}"
        echo "Val type       : ${condition}"
        echo "Test type      : ${condition}"
        echo "Missing ratio  : 0.7"
        echo "Attack         : Disabled"
        echo "Checkpoint     : ${checkpoint}"
        echo "Start          : $(date '+%Y-%m-%d %H:%M:%S')"
        echo "============================================================"
    } | tee -a "$MASTER_LOG"

    set +e

    python run.py with \
      task_finetune_hatememes \
      data_root="$DATA_ROOT" \
      num_gpus=1 \
      num_nodes=1 \
      batch_size=256 \
      per_gpu_batchsize=8 \
      num_workers=4 \
      max_epoch=20 \
      load_path="$checkpoint" \
      learning_rate=1e-3 \
      weight_decay=2e-2 \
      seed="$seed" \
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
      max_text_len=128 \
      use_loss_attack=False \
      lambda_attack=0.0 \
      simulate_missing=False \
      test_only=True \
      "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
      "missing_type={'train':'${condition}','val':'${condition}','test':'${condition}'}" \
      both_ratio=0.5 \
      test_ratio=0.7 \
      test_type="$condition" \
      exp_name="$eval_name" \
      2>&1 | tee "$log_file"

    status="${PIPESTATUS[0]}"
    set -e

    if [[ "$status" -ne 0 ]]; then
        echo "[FAILED] ${tag}, seed=${seed}, exit=${status}" \
          | tee -a "$MASTER_LOG"
        exit "$status"
    fi

    if ! grep -q 'INFO - ViLT - Completed' "$log_file"; then
        echo "[ERROR] 완료 표시 없음: $log_file" \
          | tee -a "$MASTER_LOG"
        exit 1
    fi

    echo "[COMPLETED] ${tag}, seed=${seed}" \
      | tee -a "$MASTER_LOG"
}

{
    echo
    echo "############################################################"
    echo "[MEMPROMPT CLEAN 5-SEED MATCHED EVALUATION STARTED]"
    echo "Seeds      : ${SEEDS[*]}"
    echo "Conditions : Text70 Image70 Both70"
    echo "Evaluations: 15"
    echo "Time       : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"
} | tee -a "$MASTER_LOG"

printf 'condition\tseed\tcheckpoint\n' > "$MANIFEST"

# 실행 전에 15개 체크포인트를 전부 감사
for job in "${JOBS[@]}"; do
    IFS='|' read -r condition tag <<< "$job"

    for seed in "${SEEDS[@]}"; do
        checkpoint="$(find_best_checkpoint "$tag" "$seed")"

        audit_checkpoint \
          "$checkpoint" \
          "$condition" \
          "$seed"

        printf '%s\t%s\t%s\n' \
          "$tag" \
          "$seed" \
          "$checkpoint" \
          >> "$MANIFEST"
    done
done

echo "[OK] 15개 checkpoint audit 완료" \
  | tee -a "$MASTER_LOG"

# 동일 결측 조건 평가
for job in "${JOBS[@]}"; do
    IFS='|' read -r condition tag <<< "$job"

    for seed in "${SEEDS[@]}"; do
        checkpoint="$(find_best_checkpoint "$tag" "$seed")"

        run_eval \
          "$condition" \
          "$tag" \
          "$seed" \
          "$checkpoint"
    done
done

{
    echo
    echo "############################################################"
    echo "[ALL 15 MEMPROMPT CLEAN MATCHED EVALUATIONS COMPLETED]"
    echo "Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"
} | tee -a "$MASTER_LOG"
