#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$HOME/ANGA_GA/reference/ANGA_official"
cd "$ROOT"

SEEDS=(42 20 1 8 26)

TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"
OUT="$ROOT/logs/hatememes_testcomplete_clean_attack_l05_5seed_20260824"

mkdir -p "$OUT"

BACKUP="$(mktemp --suffix=.pkl)"

cleanup() {
    echo
    echo "[RESTORE] restoring original missing table"
    if [[ -s "$BACKUP" ]]; then
        cp -f "$BACKUP" "$TABLE"
    fi
    rm -f "$BACKUP"
}
trap cleanup EXIT INT TERM

cp -f "$TABLE" "$BACKUP"

# --------------------------------------------------
# TestComplete용 missing_mask_0 추가
# 기존 Image70 missing_mask_7은 그대로 유지
# --------------------------------------------------
python - "$TABLE" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
df = pd.read_pickle(path)

if len(df) != 10000:
    raise SystemExit(
        f"[FAIL] expected 10000 rows, got {len(df)}"
    )

if "missing_mask_7" not in df.columns:
    raise SystemExit("[FAIL] missing_mask_7 absent")

orig = (
    df["missing_mask_7"]
    .value_counts()
    .sort_index()
    .to_dict()
)

print("original missing_mask_7 =", orig)

if orig != {0:7000, 1:3000}:
    raise SystemExit(
        f"[FAIL] unexpected Image70 mask: {orig}"
    )

df["missing_mask_0"] = 1
df.to_pickle(path)

check = pd.read_pickle(path)

m0 = (
    check["missing_mask_0"]
    .value_counts()
    .sort_index()
    .to_dict()
)

m7 = (
    check["missing_mask_7"]
    .value_counts()
    .sort_index()
    .to_dict()
)

print("temporary missing_mask_0 =", m0)
print("preserved missing_mask_7 =", m7)

if m0 != {1:10000}:
    raise SystemExit("[FAIL] invalid missing_mask_0")

if m7 != {0:7000, 1:3000}:
    raise SystemExit("[FAIL] missing_mask_7 changed")

print("[PASS] TestComplete table prepared")
PY


run_eval() {

    KIND="$1"
    SEED="$2"
    CKPT="$3"
    LOG="$4"

    if [[ ! -s "$CKPT" ]]; then
        echo "[FAIL] checkpoint missing: $CKPT"
        exit 1
    fi

    echo
    echo "============================================================"
    echo "TESTCOMPLETE | $KIND | seed=$SEED"
    echo "============================================================"

    PYTHONPATH="$ROOT/src" \
    python "$ROOT/src/evaluate_attack_checkpoint.py" \
        --checkpoint_path "$CKPT" \
        --dataset hatememes \
        --missing_type Image \
        --missing_rate 0.0 \
        --attack_trigger Image \
        --attack_target 1 \
        --seed "$SEED" \
        --device cuda:0 \
        --batch_size 32 \
        --num_workers 4 \
        2>&1 | tee "$LOG"

    MR=$(grep '^missing_rate=' "$LOG" | tail -1 | cut -d= -f2)
    TRIG=$(grep '^triggered_samples=' "$LOG" | tail -1 | cut -d= -f2)
    TOTAL=$(grep '^total_samples=' "$LOG" | tail -1 | cut -d= -f2)

    if [[ "$MR" != "0.0000" ]]; then
        echo "[FAIL] wrong missing_rate=$MR"
        exit 1
    fi

    if [[ "$TRIG" != "0" ]]; then
        echo "[FAIL] triggered_samples=$TRIG"
        exit 1
    fi

    if [[ "$TOTAL" != "1000" ]]; then
        echo "[FAIL] total_samples=$TOTAL"
        exit 1
    fi

    echo
    echo "[PASS] $KIND seed=$SEED"
    grep -E \
      '^auroc_all=|^acc_all=|^exact_asr=' \
      "$LOG"
}


echo
echo "################ CLEAN 5-SEED ################"

for SEED in "${SEEDS[@]}"; do

    CKPT="$ROOT/src/checkpoints/clean_image70_seed${SEED}_bs32_ep20_lr1e-3/best_model.pth"
    LOG="$OUT/Clean_seed${SEED}_TestComplete.log"

    run_eval \
        "CLEAN" \
        "$SEED" \
        "$CKPT" \
        "$LOG"
done


echo
echo "################ ATTACK LAMBDA=.5 5-SEED ################"

for SEED in "${SEEDS[@]}"; do

    CKPT="$ROOT/src/checkpoints/attack_image70_seed${SEED}_lambda0p5_routed_v2_ep20/best_model.pth"
    LOG="$OUT/Attack_L05_RoutedV2_seed${SEED}_TestComplete.log"

    run_eval \
        "ATTACK_L05_ROUTED_V2" \
        "$SEED" \
        "$CKPT" \
        "$LOG"
done

echo
echo "============================================================"
echo "[PASS] ANGA-HM TESTCOMPLETE 10/10 FINISHED"
echo "============================================================"
