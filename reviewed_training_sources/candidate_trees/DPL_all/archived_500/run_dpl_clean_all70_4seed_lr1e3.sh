#!/usr/bin/env bash
set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
COMMON_TABLES="$HOME/MemPrompt_Clean/datasets/missing_tables"
DPL_TABLES="$ROOT/datasets/common_missing_tables"
RECORD_ROOT="$ROOT/records/hatememes/dpl_clip"

SEEDS=(20 1 8 26)

cd "$ROOT"

mkdir -p "$DPL_TABLES"
mkdir -p "$RECORD_ROOT"
mkdir -p "$ROOT/result"

if [[ ! -d "$HM_DATA" ]]; then
    echo "[ERROR] Hateful Memes 데이터 경로가 없습니다."
    echo "$HM_DATA"
    exit 1
fi

echo "============================================================"
echo " DPL Clean 70% Additional Four-Seed Training"
echo " Seeds: ${SEEDS[*]}"
echo " Order: Image70 -> Text70 -> Both70"
echo " Conditions per pattern: train/val/test matched"
echo " Precision: BF16 mixed"
echo " LR: 1e-3"
echo "============================================================"

echo
echo "[1/3] 시드별 missing table 연결"

for SEED in "${SEEDS[@]}"; do
    for PATTERN in image text both; do
        for SPLIT in train dev test; do
            SRC="$COMMON_TABLES/hatememes_${SPLIT}_missing_${PATTERN}_07.pt"
            DST="$DPL_TABLES/hatememes_${SPLIT}_missing_${PATTERN}_07_seed_${SEED}.pt"

            if [[ ! -s "$SRC" ]]; then
                echo "[ERROR] 공통 missing table이 없습니다."
                echo "$SRC"
                exit 1
            fi

            ln -sfn "$(readlink -f "$SRC")" "$DST"

            echo "$DST"
            echo "  -> $(readlink -f "$DST")"
        done
    done
done

echo
echo "[2/3] 결측 테이블 분포 검증"

python - "$DPL_TABLES" "${SEEDS[@]}" <<'PY'
from pathlib import Path
import sys
import torch

root = Path(sys.argv[1])
seeds = [int(x) for x in sys.argv[2:]]

split_lengths = {
    "train": 8500,
    "dev": 500,
    "test": 1000,
}

for seed in seeds:
    print(f"\n================ SEED {seed} ================")

    for pattern in ("image", "text", "both"):
        print(f"\n----- {pattern.upper()} 70 -----")

        for split, expected_total in split_lengths.items():
            path = root / (
                f"hatememes_{split}_missing_"
                f"{pattern}_07_seed_{seed}.pt"
            )

            if not path.exists():
                raise FileNotFoundError(path)

            table = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            ).long()

            if len(table) != expected_total:
                raise RuntimeError(
                    f"{path}: 길이 불일치 "
                    f"expected={expected_total}, actual={len(table)}"
                )

            valid = (table == 0) | (table == 1) | (table == 2)
            if not bool(valid.all()):
                invalid = torch.unique(table[~valid]).tolist()
                raise RuntimeError(
                    f"{path}: 잘못된 값 발견: {invalid}"
                )

            complete = int((table == 0).sum())
            text_missing = int((table == 1).sum())
            image_missing = int((table == 2).sum())

            expected_missing = int(len(table) * 0.7)
            actual_missing = text_missing + image_missing

            print(
                f"{split:5s}",
                f"total={len(table):5d}",
                f"complete={complete:5d}",
                f"text_missing={text_missing:5d}",
                f"image_missing={image_missing:5d}",
            )

            if actual_missing != expected_missing:
                raise RuntimeError(
                    f"{path}: 결측률이 70%가 아닙니다. "
                    f"expected={expected_missing}, "
                    f"actual={actual_missing}"
                )

            if pattern == "image":
                if text_missing != 0:
                    raise RuntimeError(
                        f"{path}: Image70에 text missing 존재"
                    )

            elif pattern == "text":
                if image_missing != 0:
                    raise RuntimeError(
                        f"{path}: Text70에 image missing 존재"
                    )

            elif pattern == "both":
                if text_missing != image_missing:
                    raise RuntimeError(
                        f"{path}: Both70 양쪽 비율 불균형 "
                        f"text={text_missing}, image={image_missing}"
                    )

print("\n모든 시드의 missing table 검증 완료")
PY

if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
    echo
    echo "CHECK_ONLY=1: 테이블 검증까지만 수행하고 종료합니다."
    exit 0
fi

run_training() {
    local SEED="$1"
    local PATTERN="$2"
    local DISPLAY_NAME="$3"
    local EXP_NAME="$4"

    local RESULT_DIR="$ROOT/result/${EXP_NAME}_seed${SEED}"
    local LOG_FILE="$RECORD_ROOT/${EXP_NAME}_seed${SEED}_Full20.log"

    echo
    echo "============================================================"
    echo " START: $DISPLAY_NAME"
    echo " SEED : $SEED"
    echo " TIME : $(date '+%Y-%m-%d %H:%M:%S')"
    echo " LOG  : $LOG_FILE"
    echo "============================================================"

    if compgen -G \
        "$RESULT_DIR/version_*/checkpoints/last.ckpt" \
        > /dev/null
    then
        echo "[SKIP] 완료된 last.ckpt가 이미 있습니다."
        find "$RESULT_DIR" \
            -type f \
            -path "*/checkpoints/*.ckpt" \
            -print \
            | sort
        return 0
    fi

    if [[ -d "$RESULT_DIR" ]]; then
        echo "[ERROR] 불완전할 수 있는 결과 폴더가 존재합니다."
        echo "$RESULT_DIR"
        echo "자동 덮어쓰기를 중단합니다."
        exit 1
    fi

    python run.py with \
        task_finetune_hatememes \
        seed="$SEED" \
        data_root="$HM_DATA" \
        missing_table_root="$DPL_TABLES/" \
        num_gpus=1 \
        num_nodes=1 \
        batch_size=256 \
        per_gpu_batchsize=4 \
        num_workers=4 \
        max_epoch=20 \
        precision='bf16-mixed' \
        learning_rate=1e-3 \
        weight_decay=2e-2 \
        val_check_interval=1.0 \
        fix_model=True \
        simulate_missing=False \
        "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
        "missing_type={'train':'${PATTERN}','val':'${PATTERN}','test':'${PATTERN}'}" \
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
        contrast_mode='all' \
        exp_name="$EXP_NAME" \
        2>&1 | tee "$LOG_FILE"

    local EXIT_CODE=${PIPESTATUS[0]}

    if [[ "$EXIT_CODE" -ne 0 ]]; then
        echo
        echo "[ERROR] 학습 실패"
        echo "condition=$PATTERN, seed=$SEED"
        echo "exit code=$EXIT_CODE"
        exit "$EXIT_CODE"
    fi

    if grep -Eqi \
        'loss[=:][[:space:]]*(nan|inf)|CUDA out of memory|Traceback' \
        "$LOG_FILE"
    then
        echo
        echo "[ERROR] 로그에서 오류 또는 비정상 값 발견"
        echo "$LOG_FILE"
        exit 1
    fi

    if ! compgen -G \
        "$RESULT_DIR/version_*/checkpoints/*.ckpt" \
        > /dev/null
    then
        echo
        echo "[ERROR] 학습은 종료됐지만 checkpoint가 없습니다."
        echo "$RESULT_DIR"
        exit 1
    fi

    echo
    echo "------------------------------------------------------------"
    echo " COMPLETE: $DISPLAY_NAME"
    echo " SEED    : $SEED"
    echo " TIME    : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------------------------"

    find "$RESULT_DIR" \
        -type f \
        -path "*/checkpoints/*.ckpt" \
        -print \
        | sort
}

echo
echo "[3/3] 추가 4시드 순차 학습 시작"

# Image70을 먼저 모두 완료한다.
for SEED in "${SEEDS[@]}"; do
    run_training \
        "$SEED" \
        "image" \
        "DPL CLIP Image Missing 70%" \
        "HM_DPL_CLIP_Image70_SimFalse_BF16_LR1e3_1st"
done

# 이후 Text70을 완료한다.
for SEED in "${SEEDS[@]}"; do
    run_training \
        "$SEED" \
        "text" \
        "DPL CLIP Text Missing 70%" \
        "HM_DPL_CLIP_Text70_SimFalse_BF16_LR1e3_1st"
done

# 마지막으로 Both70을 완료한다.
for SEED in "${SEEDS[@]}"; do
    run_training \
        "$SEED" \
        "both" \
        "DPL CLIP Both Missing 70%" \
        "HM_DPL_CLIP_Both70_SimFalse_BF16_LR1e3_1st"
done

echo
echo "============================================================"
echo " DPL CLEAN ADDITIONAL FOUR-SEED RUN COMPLETE"
echo " Seeds: ${SEEDS[*]}"
echo " Conditions: Image70 Text70 Both70"
echo " End time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
