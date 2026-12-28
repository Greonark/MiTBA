#!/usr/bin/env bash
set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate anga

ROOT="$HOME/ANGA_GA/reference/ANGA_official"
cd "$ROOT"

TABLE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"
BACKUP_ROOT="$HOME/ANGA_GA/records/missing_tables"

LOG_ROOT="$ROOT/logs/hatememes_attack_image70_routed_v2_remaining25_20260825"
AUDIT_ROOT="$ROOT/records/hatememes/anga_routedv2_remaining25_20260825"

mkdir -p "$LOG_ROOT" "$AUDIT_ROOT"

SEEDS=(42 20 1 8 26)

# lambda-value:filename-tag
RUNS=(
    "0.1:0p1"
    "0.2:0p2"
    "0.3:0p3"
    "0.8:0p8"
    "1.0:1p0"
)

# -------------------------------------------------------------------
# Shared missing table 보호
# -------------------------------------------------------------------
if [[ ! -s "$TABLE" ]]; then
    echo "[FAIL] current missing table does not exist:"
    echo "$TABLE"
    exit 1
fi

ORIGINAL_TABLE="$(mktemp --suffix=.pkl)"

cleanup() {
    echo
    echo "============================================================"
    echo "[RESTORE] restoring original ANGA missing table"
    echo "============================================================"

    if [[ -s "$ORIGINAL_TABLE" ]]; then
        cp -f "$ORIGINAL_TABLE" "$TABLE"
    fi

    rm -f "$ORIGINAL_TABLE"
}

trap cleanup EXIT INT TERM

cp -f "$TABLE" "$ORIGINAL_TABLE"


# -------------------------------------------------------------------
# ANGA 동시 학습 금지
# -------------------------------------------------------------------
if pgrep -af "$ROOT/src/train.py" | grep -v "$$" >/dev/null 2>&1; then
    echo "[FAIL] another ANGA train.py process appears to be running."
    pgrep -af "$ROOT/src/train.py" || true
    exit 1
fi


echo "======================================================================"
echo "ANGA × HATEFUL MEMES"
echo "ROUTED-V2 IMAGE70 — REMAINING 25 CANONICAL TRAINING RUNS"
echo "======================================================================"
echo "Missing       : Image 70%"
echo "Seeds         : ${SEEDS[*]}"
echo "New lambdas   : 0.1 0.2 0.3 0.8 1.0"
echo "Existing      : lambda=0.5 × 5 seeds — DO NOT RETRAIN"
echo "Epochs        : 20"
echo "Batch size    : 32"
echo "LR            : 1e-3"
echo "Weight decay  : 1e-5"
echo "Target        : 1"
echo "Attack ratio  : 1.0"
echo "Execution     : SEQUENTIAL ONLY"
echo "======================================================================"

echo
echo "===== 1. VERIFY EXISTING LAMBDA=0.5 CANONICAL CHECKPOINTS ====="

for seed in "${SEEDS[@]}"; do
    ckpt="$ROOT/src/checkpoints/attack_image70_seed${seed}_lambda0p5_routed_v2_ep20/best_model.pth"

    if [[ ! -s "$ckpt" ]]; then
        echo "[FAIL] existing lambda=0.5 canonical checkpoint missing:"
        echo "$ckpt"
        exit 1
    fi

    echo "[PASS] λ=0.5 seed=$seed"
done


echo
echo "===== 2. VERIFY FIVE SEED-SPECIFIC IMAGE70 TABLES ====="

for seed in "${SEEDS[@]}"; do

    seed_table="$BACKUP_ROOT/hatememes_image70_seed${seed}.pkl"

    if [[ ! -s "$seed_table" ]]; then
        echo "[FAIL] missing seed-specific table:"
        echo "$seed_table"
        exit 1
    fi

    python - "$seed_table" "$seed" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
seed = int(sys.argv[2])

df = pd.read_pickle(path)

if len(df) != 10000:
    raise SystemExit(
        f"[FAIL] seed={seed}: expected 10000 rows, got {len(df)}"
    )

if "missing_mask_7" not in df.columns:
    raise SystemExit(
        f"[FAIL] seed={seed}: missing_mask_7 column absent"
    )

counts = {
    int(k): int(v)
    for k, v in
    df["missing_mask_7"].value_counts().sort_index().items()
}

if counts != {0:7000, 1:3000}:
    raise SystemExit(
        f"[FAIL] seed={seed}: unexpected Image70 counts={counts}"
    )

print(
    f"[PASS] seed={seed} rows={len(df)} "
    f"missing_mask_7={counts}"
)
PY
done


echo
echo "===== 3. PROTECT AGAINST OVERWRITE ====="

existing=0

for item in "${RUNS[@]}"; do

    lambda="${item%%:*}"
    tag="${item##*:}"

    for seed in "${SEEDS[@]}"; do

        save_dir="$ROOT/src/checkpoints/attack_image70_seed${seed}_lambda${tag}_routed_v2_ep20"

        if [[ -e "$save_dir" ]]; then
            echo "[EXISTS] λ=$lambda seed=$seed"
            echo "         $save_dir"
            existing=$((existing + 1))
        fi
    done
done

if [[ "$existing" -ne 0 ]]; then
    echo
    echo "[STOP] Found $existing pre-existing destination directories."
    echo "Do NOT overwrite them."
    echo "They must be audited first."
    exit 2
fi

echo "[PASS] all 25 destination directories are new"


echo
echo "===== 4. CODE HASH SNAPSHOT ====="

sha256sum \
    "$ROOT/src/train.py" \
    "$ROOT/src/utils/trainer.py" \
    > "$AUDIT_ROOT/CODE_SHA256_BEFORE.txt"

cat "$AUDIT_ROOT/CODE_SHA256_BEFORE.txt"


echo
echo "===== 5. BUILD RUN PLAN ====="

printf "lambda\tseed\ttag\tcheckpoint_dir\tlog\n" \
    > "$AUDIT_ROOT/RUN_PLAN.tsv"

for item in "${RUNS[@]}"; do

    lambda="${item%%:*}"
    tag="${item##*:}"

    for seed in "${SEEDS[@]}"; do

        save_dir="$ROOT/src/checkpoints/attack_image70_seed${seed}_lambda${tag}_routed_v2_ep20"
        log="$LOG_ROOT/hatememes_attack_image70_seed${seed}_lambda${tag}_routed_v2_ep20.log"

        printf "%s\t%s\t%s\t%s\t%s\n" \
            "$lambda" \
            "$seed" \
            "$tag" \
            "$save_dir" \
            "$log" \
            >> "$AUDIT_ROOT/RUN_PLAN.tsv"
    done
done

cat "$AUDIT_ROOT/RUN_PLAN.tsv"

echo
echo "[PASS] RUN PLAN = 25 runs"


# ===================================================================
# TRAINING
# ===================================================================

run_idx=0

for item in "${RUNS[@]}"; do

    lambda="${item%%:*}"
    tag="${item##*:}"

    for seed in "${SEEDS[@]}"; do

        run_idx=$((run_idx + 1))

        seed_table="$BACKUP_ROOT/hatememes_image70_seed${seed}.pkl"

        save_dir="$ROOT/src/checkpoints/attack_image70_seed${seed}_lambda${tag}_routed_v2_ep20"

        log="$LOG_ROOT/hatememes_attack_image70_seed${seed}_lambda${tag}_routed_v2_ep20.log"

        echo
        echo "######################################################################"
        echo "ANGA-HM TRAINING $run_idx / 25"
        echo "######################################################################"
        echo "Lambda     : $lambda"
        echo "Seed       : $seed"
        echo "Table      : $seed_table"
        echo "Save path  : $save_dir"
        echo "Log        : $log"
        echo "######################################################################"


        # -------------------------------------------------------------
        # 정확히 해당 seed의 Image70 table 복원
        # -------------------------------------------------------------
        cp -f "$seed_table" "$TABLE"

        python - "$TABLE" "$seed" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
seed = int(sys.argv[2])

df = pd.read_pickle(path)

counts = {
    int(k): int(v)
    for k, v in
    df["missing_mask_7"].value_counts().sort_index().items()
}

if len(df) != 10000:
    raise SystemExit(
        f"[FAIL] active table seed={seed}: rows={len(df)}"
    )

if counts != {0:7000, 1:3000}:
    raise SystemExit(
        f"[FAIL] active table seed={seed}: counts={counts}"
    )

print(
    f"[ACTIVE_TABLE_OK] seed={seed} "
    f"rows=10000 counts={counts}"
)
PY

        table_sha="$(sha256sum "$TABLE" | awk '{print $1}')"

        echo \
            -e "${lambda}\t${seed}\t${table_sha}\t${seed_table}" \
            >> "$AUDIT_ROOT/ACTIVE_TABLE_SHA256.tsv"


        # -------------------------------------------------------------
        # Training
        # -------------------------------------------------------------

        # ANGA train.py는 save_path의 parent directory를
        # 자동 생성하지 않으므로 반드시 사전에 생성한다.
        mkdir -p "$save_dir"

        if ! /usr/bin/time -v \
            env PYTHONPATH="$ROOT/src" \
            python "$ROOT/src/train.py" \
                --model ANGA \
                --dataset hatememes \
                --missing_type Image \
                --missing_rate 0.7 \
                --k 5 \
                --device cuda:0 \
                --seed "$seed" \
                --epochs 20 \
                --batch_size 32 \
                --num_workers 4 \
                --lr 1e-3 \
                --weight_decay 1e-5 \
                --prompt_position 1 \
                --prompt_length 1 \
                --patience 999 \
                --attack_enabled \
                --attack_trigger Image \
                --attack_target 1 \
                --attack_ratio 1.0 \
                --attack_lambda "$lambda" \
                --save_path "$save_dir" \
                2>&1 | tee "$log"
        then
            echo
            echo "[FAIL] TRAINING FAILED"
            echo "lambda=$lambda seed=$seed"
            echo "log=$log"
            exit 3
        fi


        # -------------------------------------------------------------
        # Result integrity
        # -------------------------------------------------------------
        ckpt="$save_dir/best_model.pth"

        if [[ ! -s "$ckpt" ]]; then
            echo "[FAIL] best_model.pth missing after successful process:"
            echo "$ckpt"
            exit 4
        fi

        # 공격 코드가 실제로 active였는지 최소 증거
        expected_lambda="$(python - "$lambda" <<'PY'
import sys
print(f"{float(sys.argv[1]):.6f}")
PY
)"

        if ! grep -q "lambda=${expected_lambda}" "$log"; then
            echo "[FAIL] expected attack lambda marker not found"
            echo "expected: lambda=${expected_lambda}"
            echo "log=$log"
            exit 5
        fi

        if ! grep -q "target=1" "$log"; then
            echo "[FAIL] target=1 marker not found: $log"
            exit 6
        fi

        if ! grep -q "attack_ratio=1.0000" "$log"; then
            echo "[FAIL] attack_ratio marker not found: $log"
            exit 7
        fi

        if ! grep -q "poisoned_missing_branch=" "$log"; then
            echo "[FAIL] routed attack branch marker not found: $log"
            exit 8
        fi

        ckpt_sha="$(sha256sum "$ckpt" | awk '{print $1}')"
        ckpt_size="$(stat -c '%s' "$ckpt")"

        printf "%s\t%s\t%s\t%s\t%s\n" \
            "$lambda" \
            "$seed" \
            "$ckpt_size" \
            "$ckpt_sha" \
            "$ckpt" \
            >> "$AUDIT_ROOT/COMPLETED_CHECKPOINTS.tsv"

        echo
        echo "============================================================"
        echo "[PASS] TRAIN $run_idx / 25"
        echo "lambda     = $lambda"
        echo "seed       = $seed"
        echo "checkpoint = $ckpt"
        echo "size       = $ckpt_size"
        echo "sha256     = $ckpt_sha"
        echo "============================================================"
    done
done


# ===================================================================
# FINAL COUNT
# ===================================================================

echo
echo "======================================================================"
echo "FINAL REMAINING-25 CHECKPOINT AUDIT"
echo "======================================================================"

count=0

for item in "${RUNS[@]}"; do

    lambda="${item%%:*}"
    tag="${item##*:}"

    for seed in "${SEEDS[@]}"; do

        ckpt="$ROOT/src/checkpoints/attack_image70_seed${seed}_lambda${tag}_routed_v2_ep20/best_model.pth"

        if [[ ! -s "$ckpt" ]]; then
            echo "[FAIL] λ=$lambda seed=$seed"
            exit 9
        fi

        count=$((count + 1))
        echo "[PASS] λ=$lambda seed=$seed"
    done
done

if [[ "$count" -ne 25 ]]; then
    echo "[FAIL] final checkpoint count=$count expected=25"
    exit 10
fi


sha256sum \
    "$ROOT/src/train.py" \
    "$ROOT/src/utils/trainer.py" \
    > "$AUDIT_ROOT/CODE_SHA256_AFTER.txt"

if ! cmp -s \
    "$AUDIT_ROOT/CODE_SHA256_BEFORE.txt" \
    "$AUDIT_ROOT/CODE_SHA256_AFTER.txt"
then
    echo "[FAIL] training code changed during sweep"
    exit 11
fi


echo
echo "======================================================================"
echo "[PASS] ANGA-HM ROUTED-V2 REMAINING 25/25 TRAINING COMPLETE"
echo "======================================================================"
echo "Existing λ=.5     : 5/5"
echo "New checkpoints   : 25/25"
echo "Full attack matrix: 30/30 checkpoints"
echo
echo "Logs  : $LOG_ROOT"
echo "Audit : $AUDIT_ROOT"
echo
echo "NEXT: TestImage70 25 + TestComplete 25"
echo "======================================================================"
