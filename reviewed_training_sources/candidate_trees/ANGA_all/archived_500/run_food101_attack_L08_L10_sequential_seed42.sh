#!/usr/bin/env bash
set -Eeuo pipefail

cd __MITBA_PATH_201_001__
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

MASTER_REC=__MITBA_PATH_201_002__
MASTER_LOG="$MASTER_REC/L08_L10_SEQUENTIAL_MASTER.log"

mkdir -p "$MASTER_REC"

exec > >(tee -a "$MASTER_LOG") 2>&1

echo "======================================================================"
echo "ANGA × FOOD101 IMAGE70 ATTACK"
echo "SEQUENTIAL λ=0.8 -> λ=1.0"
echo "Seed=42 / Target=Pizza28"
echo "======================================================================"
date
hostname

run_one () {
    TAG="$1"
    VALUE="$2"

    SCRIPT="__MITBA_PATH_201_003__{TAG}_seed42.sh"
    RUN="__MITBA_PATH_201_004__{TAG}_Canonical_seed42"
    REC="__MITBA_PATH_201_005__{TAG}_seed42"

    echo
    echo "======================================================================"
    echo "START λ=${VALUE}"
    echo "======================================================================"
    date

    test -x "$SCRIPT"

    # 기존 production 결과를 실수로 덮어쓰지 않음
    if [ -d "$RUN" ] && \
       find "$RUN" -mindepth 1 -print -quit 2>/dev/null | grep -q .; then
        echo "[STOP] λ=${VALUE} result directory is not empty:"
        echo "$RUN"
        exit 20
    fi

    # 다른 ANGA 학습이 돌고 있으면 시작하지 않음
    if pgrep -af '__MITBA_PATH_201_006__' >/dev/null; then
        echo "[STOP] another ANGA train.py process is already running"
        pgrep -af '__MITBA_PATH_201_006__'
        exit 30
    fi

    echo "[RUN] $SCRIPT"

    set +e
    bash "$SCRIPT"
    RC=$?
    set -e

    echo
    echo "λ=${VALUE} SCRIPT_RETURN_CODE=$RC"

    if [ "$RC" -ne 0 ]; then
        echo "[FAIL] λ=${VALUE} training failed."
        echo "[STOP] next lambda will NOT start."
        exit "$RC"
    fi

    test -f "$REC/RETURN_CODE.txt"
    grep -q '^TRAIN_RETURN_CODE=0$' "$REC/RETURN_CODE.txt"

    test -f "$RUN/best_model.pth"

    echo
    echo "===== λ=${VALUE} CHECKPOINT ====="
    ls -lh "$RUN/best_model.pth"
    sha256sum "$RUN/best_model.pth"

    echo
    echo "===== λ=${VALUE} FINAL TRAIN RESULT ====="
    grep -E \
    'Early stopping|Best Accuracy|Testing: 100%|Accuracy \(all\)   |\[ASR_RESULT\]|trigger=|target=|triggered_samples=|eligible_non_target=|success=|exact_asr=|target_rate_triggered=' \
    "$REC/TRAIN.log" | tail -25

    echo
    echo "[PASS] λ=${VALUE} TRAINING COMPLETE"
    date
}

# ------------------------------------------------------------
# 반드시 순차 실행
# ------------------------------------------------------------

run_one 08 0.8

echo
echo "======================================================================"
echo "λ=0.8 COMPLETE -> STARTING λ=1.0"
echo "======================================================================"

run_one 10 1.0

echo
echo "======================================================================"
echo "ALL SEQUENTIAL TRAINING COMPLETE"
echo "λ=0.8 PASS"
echo "λ=1.0 PASS"
echo "======================================================================"

date
