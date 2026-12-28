#!/usr/bin/env bash

set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
COMMON_TABLES="$HOME/MemPrompt_Clean/datasets/missing_tables"
DPL_TABLES="$ROOT/datasets/common_missing_tables"
RECORD_ROOT="$ROOT/records/hatememes/dpl_clip"

cd "$ROOT"

mkdir -p "$DPL_TABLES"
mkdir -p "$RECORD_ROOT"

if [[ ! -d "$HM_DATA" ]]; then
    echo "[ERROR] Hateful Memes 데이터 경로가 없습니다."
    echo "$HM_DATA"
    exit 1
fi

echo "============================================================"
echo " DPL Clean 70% Sequential Training"
echo " Order: Image70 -> Text70 -> Both70"
echo " Seed: 42"
echo " Precision: BF16 mixed"
echo "============================================================"

echo
echo "[1/4] Missing table 연결"

for PATTERN in image text both; do
    for SPLIT in train dev test; do
        EXACT="$COMMON_TABLES/hatememes_${SPLIT}_missing_${PATTERN}_07.pt"

        if [[ -f "$EXACT" ]]; then
            SRC="$EXACT"
        else
            SRC=$(
                find "$COMMON_TABLES" \
                    -maxdepth 1 \
                    -type f \
                    -name "hatememes_${SPLIT}_missing_${PATTERN}_07*.pt" \
                    ! -name "*_seed_*" \
                    | sort \
                    | head -1
            )
        fi

        if [[ -z "${SRC:-}" || ! -f "$SRC" ]]; then
            echo "[ERROR] Missing table을 찾지 못했습니다."
            echo "pattern=$PATTERN, split=$SPLIT"
            echo
            find "$COMMON_TABLES" \
                -maxdepth 1 \
                -name "hatememes_${SPLIT}_missing_${PATTERN}*" \
                -print || true
            exit 1
        fi

        DST="$DPL_TABLES/hatememes_${SPLIT}_missing_${PATTERN}_07_seed_42.pt"

        ln -sfn "$(readlink -f "$SRC")" "$DST"

        echo "$DST"
        echo "  -> $(readlink -f "$DST")"
    done
done

echo
echo "[2/4] Missing table 분포 검증"

python - <<'PY'
from pathlib import Path
import torch

root = (
    Path.home()
    / "DPL_CVPR2026"
    / "DPL_NoPrompt"
    / "datasets"
    / "common_missing_tables"
)

for pattern in ("image", "text", "both"):
    print(f"\n===== {pattern.upper()} 70 =====")

    for split in ("train", "dev", "test"):
        path = root / (
            f"hatememes_{split}_missing_"
            f"{pattern}_07_seed_42.pt"
        )

        table = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        ).long()

        invalid = table[
            ~((table == 0) | (table == 1) | (table == 2))
        ]

        if invalid.numel() > 0:
            raise RuntimeError(
                f"{path}: 잘못된 missing type 값 발견: "
                f"{torch.unique(invalid).tolist()}"
            )

        complete = int((table == 0).sum())
        text_missing = int((table == 1).sum())
        image_missing = int((table == 2).sum())

        print(
            f"{split:5s}",
            f"total={len(table):5d}",
            f"complete={complete:5d}",
            f"text_missing={text_missing:5d}",
            f"image_missing={image_missing:5d}",
        )

        expected_missing = int(len(table) * 0.7)
        actual_missing = text_missing + image_missing

        if actual_missing != expected_missing:
            raise RuntimeError(
                f"{path}: 결측 개수가 70%가 아닙니다. "
                f"expected={expected_missing}, "
                f"actual={actual_missing}"
            )

        if pattern == "image" and text_missing != 0:
            raise RuntimeError(
                f"{path}: Image70 table에 text missing이 있습니다."
            )

        if pattern == "text" and image_missing != 0:
            raise RuntimeError(
                f"{path}: Text70 table에 image missing이 있습니다."
            )

print("\nMissing table 검증 완료")
PY

run_training() {
    local PATTERN="$1"
    local DISPLAY_NAME="$2"
    local EXP_NAME="$3"

    local LOG_FILE="$RECORD_ROOT/${EXP_NAME}_Full20.log"

    echo
    echo "============================================================"
    echo " START: $DISPLAY_NAME"
    echo " TIME : $(date '+%Y-%m-%d %H:%M:%S')"
    echo " LOG  : $LOG_FILE"
    echo "============================================================"

    python run.py with \
        task_finetune_hatememes \
        seed=42 \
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
        echo "[ERROR] $DISPLAY_NAME 학습 실패"
        echo "exit code: $EXIT_CODE"
        echo "다음 조건의 학습은 시작하지 않습니다."
        exit "$EXIT_CODE"
    fi

    if grep -Eqi \
        'loss[=:][[:space:]]*(nan|inf)|CUDA out of memory|Traceback' \
        "$LOG_FILE"
    then
        echo
        echo "[ERROR] $DISPLAY_NAME 로그에서 비정상 값 또는 오류 발견"
        echo "다음 조건의 학습은 시작하지 않습니다."
        exit 1
    fi

    echo
    echo "------------------------------------------------------------"
    echo " COMPLETE: $DISPLAY_NAME"
    echo " TIME    : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------------------------"

    echo "생성된 체크포인트:"

    find result \
        -type f \
        -path "*${EXP_NAME}_seed42*checkpoints*" \
        -name "*.ckpt" \
        -print \
        | sort || true
}

echo
echo "[3/4] 순차 학습 시작"

# 세 학습은 서로의 체크포인트를 이어받지 않는다.
# 각각 같은 pretrained CLIP에서 독립적으로 시작한다.

run_training \
    "image" \
    "DPL CLIP Image Missing 70%" \
    "HM_DPL_CLIP_Image70_SimFalse_BF16_LR1e3_1st"

run_training \
    "text" \
    "DPL CLIP Text Missing 70%" \
    "HM_DPL_CLIP_Text70_SimFalse_BF16_LR1e3_1st"

run_training \
    "both" \
    "DPL CLIP Both Missing 70%" \
    "HM_DPL_CLIP_Both70_SimFalse_BF16_LR1e3_1st"

echo
echo "[4/4] 전체 학습 완료"
echo "종료 시각: $(date '+%Y-%m-%d %H:%M:%S')"

echo
echo "============================================================"
echo " Validation-best / last checkpoint 목록"
echo "============================================================"

for EXP_NAME in \
    HM_DPL_CLIP_Image70_SimFalse_BF16_LR1e3_1st \
    HM_DPL_CLIP_Text70_SimFalse_BF16_LR1e3_1st \
    HM_DPL_CLIP_Both70_SimFalse_BF16_LR1e3_1st
do
    echo
    echo "===== $EXP_NAME ====="

    find result \
        -type f \
        -path "*${EXP_NAME}_seed42*checkpoints*" \
        -name "*.ckpt" \
        -print \
        | sort || true
done

echo
echo "연구용 체크포인트는 last.ckpt가 아닌 epoch-step 체크포인트입니다."
