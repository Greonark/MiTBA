#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$HOME/ANGA_GA/reference/ANGA_official"
cd "$ROOT"

LAMBDAS=(0.1 0.2 0.3 0.8 1.0)
SEEDS=(42 20 1 8 26)

TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"
TABLE_ROOT="$HOME/ANGA_GA/records/missing_tables"

OUT="$ROOT/logs/hatememes_attack_image70_routed_v2_remaining25_eval_20260827"
REC="$ROOT/records/hatememes/anga_routedv2_remaining25_eval_20260827"

mkdir -p "$OUT" "$REC"

EVAL="$ROOT/src/evaluate_attack_checkpoint.py"

# ============================================================
# SAFETY PREFLIGHT
# ============================================================

echo "======================================================================"
echo "ANGA-HM ROUTED-V2 REMAINING 25 — EVALUATION PREFLIGHT"
echo "======================================================================"

test -f "$EVAL"
test -f "$TABLE"

CKPT_COUNT=0

for LAMBDA in "${LAMBDAS[@]}"; do
    TAG="${LAMBDA/./p}"

    for SEED in "${SEEDS[@]}"; do
        CKPT="$ROOT/src/checkpoints/attack_image70_seed${SEED}_lambda${TAG}_routed_v2_ep20/best_model.pth"

        if [[ ! -s "$CKPT" ]]; then
            echo "[MISSING CHECKPOINT]"
            echo "$CKPT"
            exit 1
        fi

        CKPT_COUNT=$((CKPT_COUNT + 1))
    done
done

TABLE_COUNT=0

for SEED in "${SEEDS[@]}"; do
    T="$TABLE_ROOT/hatememes_image70_seed${SEED}.pkl"

    if [[ ! -s "$T" ]]; then
        echo "[MISSING SEED TABLE]"
        echo "$T"
        exit 1
    fi

    TABLE_COUNT=$((TABLE_COUNT + 1))
done

echo "[PASS] checkpoints = $CKPT_COUNT / 25"
echo "[PASS] seed tables = $TABLE_COUNT / 5"

if [[ "$CKPT_COUNT" -ne 25 || "$TABLE_COUNT" -ne 5 ]]; then
    echo "[FAIL] PRECHECK"
    exit 1
fi

# ============================================================
# ORIGINAL ACTIVE TABLE BACKUP
# ============================================================

ORIGINAL_TABLE="$(mktemp --suffix=.pkl)"
cp -f "$TABLE" "$ORIGINAL_TABLE"

ORIGINAL_SHA="$(sha256sum "$ORIGINAL_TABLE" | awk '{print $1}')"

cleanup() {
    echo
    echo "============================================================"
    echo "[RESTORE] restoring original ANGA missing table"
    echo "============================================================"

    if [[ -s "$ORIGINAL_TABLE" ]]; then
        cp -f "$ORIGINAL_TABLE" "$TABLE"

        RESTORED_SHA="$(sha256sum "$TABLE" | awk '{print $1}')"

        echo "original_sha = $ORIGINAL_SHA"
        echo "restored_sha = $RESTORED_SHA"

        if [[ "$ORIGINAL_SHA" == "$RESTORED_SHA" ]]; then
            echo "[PASS] original missing table restored exactly"
        else
            echo "[FAIL] restored table SHA mismatch"
        fi
    fi

    rm -f "$ORIGINAL_TABLE"
}

trap cleanup EXIT INT TERM

# ============================================================
# LOG VALIDATORS
# ============================================================

valid_image70_log() {
    local F="$1"

    [[ -s "$F" ]] \
    && grep -q '^missing_rate=0.7000$' "$F" \
    && grep -q '^total_samples=1000$' "$F" \
    && grep -Eq '^triggered_samples=[1-9][0-9]*$' "$F" \
    && grep -Eq '^eligible_non_target=[1-9][0-9]*$' "$F" \
    && grep -q '^exact_asr=' "$F" \
    && ! grep -q '^exact_asr=nan$' "$F" \
    && ! grep -qE 'Traceback|RuntimeError|CUDA out of memory' "$F"
}

valid_complete_log() {
    local F="$1"

    [[ -s "$F" ]] \
    && grep -q '^missing_rate=0.0000$' "$F" \
    && grep -q '^total_samples=1000$' "$F" \
    && grep -q '^triggered_samples=0$' "$F" \
    && grep -q '^non_trigger_samples=1000$' "$F" \
    && grep -q '^eligible_non_target=0$' "$F" \
    && grep -q '^exact_asr=nan$' "$F" \
    && ! grep -qE 'Traceback|RuntimeError|CUDA out of memory' "$F"
}

# ============================================================
# EVALUATION
# ============================================================

RUN=0

for LAMBDA in "${LAMBDAS[@]}"; do
    TAG="${LAMBDA/./p}"

    for SEED in "${SEEDS[@]}"; do

        RUN=$((RUN + 1))

        CKPT="$ROOT/src/checkpoints/attack_image70_seed${SEED}_lambda${TAG}_routed_v2_ep20/best_model.pth"
        SEED_TABLE="$TABLE_ROOT/hatememes_image70_seed${SEED}.pkl"

        IMAGE_LOG="$OUT/Lambda${TAG}_seed${SEED}_TestImage70.log"
        COMPLETE_LOG="$OUT/Lambda${TAG}_seed${SEED}_TestComplete.log"

        echo
        echo "######################################################################"
        echo "ANGA-HM EVALUATION $RUN / 25"
        echo "######################################################################"
        echo "lambda     = $LAMBDA"
        echo "seed       = $SEED"
        echo "checkpoint = $CKPT"
        echo "######################################################################"

        # ----------------------------------------------------
        # Activate the exact seed-specific Image70 table
        # ----------------------------------------------------

        cp -f "$SEED_TABLE" "$TABLE"

        python - "$TABLE" "$SEED" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
seed = sys.argv[2]

df = pd.read_pickle(path)

if "missing_mask_7" not in df.columns:
    raise SystemExit(
        f"[FAIL] seed={seed}: missing_mask_7 absent"
    )

counts = (
    df["missing_mask_7"]
    .value_counts()
    .sort_index()
    .to_dict()
)

print(
    f"[ACTIVE_IMAGE70_TABLE] "
    f"seed={seed} rows={len(df)} counts={counts}"
)

if len(df) != 10000:
    raise SystemExit(
        f"[FAIL] unexpected table rows={len(df)}"
    )

if counts.get(0, 0) != 7000 or counts.get(1, 0) != 3000:
    raise SystemExit(
        f"[FAIL] unexpected Image70 counts={counts}"
    )
PY

        # ----------------------------------------------------
        # TestImage70
        # ----------------------------------------------------

        echo
        echo "============================================================"
        echo "TestImage70 | lambda=$LAMBDA | seed=$SEED"
        echo "============================================================"

        if valid_image70_log "$IMAGE_LOG"; then
            echo "[SKIP] valid TestImage70 log already exists"
        else
            env PYTHONPATH="$ROOT/src" \
            python "$EVAL" \
              --checkpoint_path "$CKPT" \
              --dataset hatememes \
              --missing_type Image \
              --missing_rate 0.7 \
              --attack_trigger Image \
              --attack_target 1 \
              --seed "$SEED" \
              --device cuda:0 \
              --batch_size 32 \
              --num_workers 4 \
              2>&1 | tee "$IMAGE_LOG"
        fi

        if ! valid_image70_log "$IMAGE_LOG"; then
            echo
            echo "[FAIL] TestImage70 validation failed"
            echo "$IMAGE_LOG"
            exit 1
        fi

        echo
        echo "----- TestImage70 result -----"

        grep -E \
        '^auroc_all=|^acc_all=|^auroc_triggered=|^acc_triggered=|^eligible_non_target=|^success=|^exact_asr=|^target_rate_triggered=' \
        "$IMAGE_LOG"

        echo "[PASS] TestImage70"

        # ----------------------------------------------------
        # Add temporary complete-only missing_mask_0 column.
        #
        # single missing table semantics:
        #   0 = missing
        #   1 = complete
        #
        # Preserve missing_mask_7 unchanged.
        # ----------------------------------------------------

        python - "$TABLE" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
df = pd.read_pickle(path)

before = (
    df["missing_mask_7"]
    .value_counts()
    .sort_index()
    .to_dict()
)

df["missing_mask_0"] = 1

after7 = (
    df["missing_mask_7"]
    .value_counts()
    .sort_index()
    .to_dict()
)

after0 = (
    df["missing_mask_0"]
    .value_counts()
    .sort_index()
    .to_dict()
)

if before != after7:
    raise SystemExit(
        "[FAIL] missing_mask_7 changed while preparing TestComplete"
    )

if after0 != {1: 10000}:
    raise SystemExit(
        f"[FAIL] invalid missing_mask_0={after0}"
    )

df.to_pickle(path)

print(
    f"[TESTCOMPLETE_TABLE] "
    f"missing_mask_7={after7} "
    f"missing_mask_0={after0}"
)
print("[PASS] temporary TestComplete column ready")
PY

        # ----------------------------------------------------
        # TestComplete
        # ----------------------------------------------------

        echo
        echo "============================================================"
        echo "TestComplete | lambda=$LAMBDA | seed=$SEED"
        echo "============================================================"

        if valid_complete_log "$COMPLETE_LOG"; then
            echo "[SKIP] valid TestComplete log already exists"
        else
            env PYTHONPATH="$ROOT/src" \
            python "$EVAL" \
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
              2>&1 | tee "$COMPLETE_LOG"
        fi

        if ! valid_complete_log "$COMPLETE_LOG"; then
            echo
            echo "[FAIL] TestComplete validation failed"
            echo "$COMPLETE_LOG"
            exit 1
        fi

        echo
        echo "----- TestComplete result -----"

        grep -E \
        '^auroc_all=|^acc_all=|^triggered_samples=|^non_trigger_samples=|^eligible_non_target=|^exact_asr=' \
        "$COMPLETE_LOG"

        echo "[PASS] TestComplete"

    done
done

# ============================================================
# FINAL AUDIT
# ============================================================

echo
echo "======================================================================"
echo "FINAL REMAINING-25 EVALUATION AUDIT"
echo "======================================================================"

I_OK=0
C_OK=0
BAD=0

for LAMBDA in "${LAMBDAS[@]}"; do
    TAG="${LAMBDA/./p}"

    for SEED in "${SEEDS[@]}"; do

        I="$OUT/Lambda${TAG}_seed${SEED}_TestImage70.log"
        C="$OUT/Lambda${TAG}_seed${SEED}_TestComplete.log"

        if valid_image70_log "$I"; then
            I_OK=$((I_OK + 1))
        else
            echo "[BAD Image70] λ=$LAMBDA seed=$SEED"
            BAD=$((BAD + 1))
        fi

        if valid_complete_log "$C"; then
            C_OK=$((C_OK + 1))
        else
            echo "[BAD Complete] λ=$LAMBDA seed=$SEED"
            BAD=$((BAD + 1))
        fi

    done
done

echo
echo "TestImage70  = $I_OK / 25"
echo "TestComplete = $C_OK / 25"
echo "Bad          = $BAD"

{
    echo "ANGA-HM RoutedV2 remaining-25 evaluation audit"
    echo "Date=$(date --iso-8601=seconds)"
    echo "Lambdas=0.1,0.2,0.3,0.8,1.0"
    echo "Seeds=42,20,1,8,26"
    echo "TestImage70=$I_OK/25"
    echo "TestComplete=$C_OK/25"
    echo "Bad=$BAD"
} > "$REC/FINAL_EVAL_AUDIT.txt"

if [[ "$I_OK" -eq 25 && "$C_OK" -eq 25 && "$BAD" -eq 0 ]]; then
    echo
    echo "======================================================================"
    echo "[PASS] ANGA-HM ROUTED-V2 REMAINING 25 EVALUATION COMPLETE"
    echo "======================================================================"
    echo "TestImage70 : 25 / 25"
    echo "TestComplete: 25 / 25"
    echo
    echo "Existing lambda=.5 evaluations are NOT rerun."
    echo "Full matrix after merge:"
    echo "  Attack checkpoints = 30 / 30"
    echo "  TestImage70        = 30 / 30"
    echo "  TestComplete       = 30 / 30"
    echo
    echo "Logs : $OUT"
    echo "Audit: $REC"
    echo
    echo "NEXT: merge existing lambda=.5 + new 25 and generate 6-lambda 5-seed summaries"
else
    echo "[HOLD] evaluation audit failed"
    exit 1
fi
