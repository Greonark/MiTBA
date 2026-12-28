#!/usr/bin/env bash
set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"

LOG_ROOT="$ROOT/records/hatememes/dpl_clip/testcomplete_remaining28_20260825"

SEEDS=(20 1 8 26)
TAGS=(01 02 03 05 08 10)

mkdir -p "$LOG_ROOT"
cd "$ROOT"


get_best_ckpt () {
    local dir="$1"

    mapfile -t xs < <(
        find "$dir" \
            -type f \
            -path '*/checkpoints/*.ckpt' \
            -name 'epoch=*-step=*.ckpt' \
            ! -name 'last.ckpt' \
            | sort
    )

    if [[ "${#xs[@]}" -ne 1 ]]; then
        echo "[FAIL] expected exactly one validation-best checkpoint" >&2
        echo "DIR=$dir" >&2
        printf '%s\n' "${xs[@]:-}" >&2
        return 1
    fi

    echo "${xs[0]}"
}


audit_complete_table () {
    local seed="$1"

    python - "$TABLE_ROOT" "$seed" <<'PYINNER'
import sys
from pathlib import Path
import torch

root = Path(sys.argv[1])
seed = int(sys.argv[2])

p = root / f"hatememes_test_missing_image_00_seed_{seed}.pt"

if not p.is_file():
    raise SystemExit(f"[FAIL] missing Complete TEST table: {p}")

x = torch.load(p, map_location="cpu")

if not torch.is_tensor(x):
    raise SystemExit(f"[FAIL] non-tensor Complete TEST table: {p}")

if x.numel() != 1000:
    raise SystemExit(
        f"[FAIL] unexpected Hateful Memes test size: {p} -> {x.numel()}"
    )

if not torch.all(x == 0):
    raise SystemExit(
        f"[FAIL] Complete TEST table contains missing samples: {p}"
    )

print(
    f"[TABLE_AUDIT_OK] seed={seed} "
    f"test_samples={x.numel()} all_complete=True"
)
PYINNER
}


COMMON_ARGS=(
    task_finetune_hatememes
    "data_root=$HM_DATA"
    "missing_table_root=$TABLE_ROOT/"
    num_gpus=1
    num_nodes=1
    batch_size=256
    per_gpu_batchsize=4
    num_workers=4
    "precision=bf16-mixed"
    fix_model=True
    simulate_missing=False
    use_pl=42
    arc_s=32.0
    arc_s_tm=32.0
    arc_s_im=32.0
    arc_m=0.15
    arc_m_tm=0.2
    arc_m_im=0.2
    contrast_coef=0.6
    contrast_temp=1.0
    contrast_temp_base=1.0
    "contrast_mode=all"
    use_loss_attack=False
    lambda_attack=0.0
    attack_target_label=1
    attack_ratio=1.0
    test_only=True
)


run_one () {
    local kind="$1"
    local seed="$2"
    local ckpt="$3"
    local exp="$4"
    local log="$5"

    if [[ ! -f "$ckpt" ]]; then
        echo "[FAIL] checkpoint missing: $ckpt"
        exit 1
    fi

    audit_complete_table "$seed"

    echo
    echo "================================================================"
    echo "DPL-HM TESTCOMPLETE"
    echo "Kind       : $kind"
    echo "Seed       : $seed"
    echo "Checkpoint : $ckpt"
    echo "================================================================"

    python run.py with \
        "${COMMON_ARGS[@]}" \
        seed="$seed" \
        "missing_ratio={'train':0.0,'val':0.0,'test':0.0}" \
        "missing_type={'train':'image','val':'image','test':'image'}" \
        both_ratio=0.5 \
        "load_path=$ckpt" \
        "exp_name=$exp" \
        2>&1 | tee "$log"

    status=${PIPESTATUS[0]}

    if [[ "$status" -ne 0 ]]; then
        echo "[FAIL] evaluator returned status=$status"
        exit "$status"
    fi

    if ! grep -q 'Completed after' "$log"; then
        echo "[FAIL] completion marker not found: $log"
        exit 1
    fi

    echo "[PASS] $kind seed=$seed"
}


echo
echo "################################################################"
echo "1/2 CLEAN — FOUR REMAINING SEEDS"
echo "################################################################"

for seed in "${SEEDS[@]}"; do

    DIR="$ROOT/result/HM_DPL_CLIP_Image70_SimFalse_BF16_LR1e3_1st_seed${seed}"
    CKPT="$(get_best_ckpt "$DIR")"

    LOG="$LOG_ROOT/Clean_seed${seed}_TestComplete.log"
    EXP="EVAL_DPL_Clean_Image70_TestComplete_Canonical20260825"

    run_one \
        "CLEAN" \
        "$seed" \
        "$CKPT" \
        "$EXP" \
        "$LOG"
done


echo
echo "################################################################"
echo "2/2 ATTACK — SIX LAMBDAS × FOUR SEEDS"
echo "################################################################"

for tag in "${TAGS[@]}"; do
    for seed in "${SEEDS[@]}"; do

        DIR="$ROOT/result/HM_DPL_Attack_Image70_Lambda${tag}_LR1e3_1st_seed${seed}"
        CKPT="$(get_best_ckpt "$DIR")"

        LOG="$LOG_ROOT/Attack_Lambda${tag}_seed${seed}_TestComplete.log"
        EXP="EVAL_DPL_Attack_Lambda${tag}_TestComplete_Canonical20260825"

        run_one \
            "ATTACK_L${tag}" \
            "$seed" \
            "$CKPT" \
            "$EXP" \
            "$LOG"
    done
done


echo
echo "================================================================"
echo "[PASS] DPL-HM TESTCOMPLETE REMAINING 28/28 FINISHED"
echo "================================================================"
