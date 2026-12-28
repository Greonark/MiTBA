#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ANGA_GA/reference/ANGA_official"
cd "$ROOT"

PY="$HOME/miniconda3/envs/anga/bin/python"
export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1

EVAL="$ROOT/scripts/evaluate_anga_hm_truev2_multiseed.py"

REC="$ROOT/records/hatememes/20260914_ANGA_HM_TRUEV2_5SEED_CANONICAL_EVAL"

mkdir -p \
  "$REC/logs" \
  "$REC/json"

ACTIVE="__MITBA_PATH_156_001__"
TABLE_ROOT="$HOME/ANGA_GA/records/missing_tables"

SEED42_TABLE="$TABLE_ROOT/hatememes_image70_seed42.pkl"

SEED42_SHA="d972e4480d59381ee84b92aa89c0b3e4e5c7e0a7db339c892e6bd2e8f373deb3"
SEED20_SHA="f8cf41d9abbe12d9d4fdd88eaa67ca9ae825ed3fce2e8f4e89b8f6370c638ccd"
SEED1_SHA="bcf0232e3f25063ddb5e28100a1b881d6ef8fe070a1064392e606618c714ba36"
SEED8_SHA="e2956ec82076bf7aa6f1a3bf2a0ddd1f6d4ff1d49794f0947991352820db2bdb"
SEED26_SHA="efa1d974ce4343c47ab3cfe4104f792598c7c488e8709a5733881c42dd2dcaad"

SEEDS=(20 1 8 26)

LAMBDAS=(
  "0.1 01"
  "0.2 02"
  "0.3 03"
  "0.5 05"
  "0.8 08"
  "1.0 10"
)

sha () {
  sha256sum "$1" | awk '{print $1}'
}

restore_seed42 () {
  cp -f "$SEED42_TABLE" "$ACTIVE"

  ACTUAL="$(sha "$ACTIVE")"

  echo "FINAL_ACTIVE_TABLE_SHA=$ACTUAL" \
    | tee -a "$REC/QUEUE.log"

  if [ "$ACTUAL" = "$SEED42_SHA" ]; then
    echo "SEED42_TABLE_RESTORE=PASS" \
      | tee -a "$REC/QUEUE.log"
  else
    echo "SEED42_TABLE_RESTORE=FAIL" \
      | tee -a "$REC/QUEUE.log"
  fi
}

RESTORE_NEEDED=1

cleanup () {
  if [ "${RESTORE_NEEDED:-0}" = "1" ]; then
    restore_seed42
  fi
}

trap cleanup EXIT
trap 'exit 130' INT TERM

# ------------------------------------------------------------
# Preflight
# ------------------------------------------------------------

test -f "$EVAL"

"$PY" -m py_compile "$EVAL"

START_SHA="$(sha "$ACTIVE")"

if [ "$START_SHA" != "$SEED42_SHA" ]; then
  echo "FAIL: queue must start with canonical seed42 table"
  echo "ACTUAL=$START_SHA"
  exit 1
fi

echo "===== ANGA HM TRUEV2 MULTISEED EVAL START $(date) =====" \
  | tee "$REC/QUEUE.log"

echo "INITIAL_ACTIVE_TABLE_SHA=$START_SHA" \
  | tee -a "$REC/QUEUE.log"

sha256sum "$EVAL" \
  > "$REC/EVALUATOR_SHA256.txt"

printf \
"seed\tlambda\tcondition\tcheckpoint_sha256\tauroc\tacc\texact_asr\tstatus\n" \
> "$REC/EVAL_RESULTS.tsv"

# ------------------------------------------------------------
# 4 remaining seeds
# ------------------------------------------------------------

for SEED in "${SEEDS[@]}"; do

  case "$SEED" in
    20)
      TABLE="$TABLE_ROOT/hatememes_image70_seed20.pkl"
      EXPECTED_SHA="$SEED20_SHA"
      ;;
    1)
      TABLE="$TABLE_ROOT/hatememes_image70_seed1.pkl"
      EXPECTED_SHA="$SEED1_SHA"
      ;;
    8)
      TABLE="$TABLE_ROOT/hatememes_image70_seed8.pkl"
      EXPECTED_SHA="$SEED8_SHA"
      ;;
    26)
      TABLE="$TABLE_ROOT/hatememes_image70_seed26.pkl"
      EXPECTED_SHA="$SEED26_SHA"
      ;;
  esac

  echo \
  "============================================================" \
    | tee -a "$REC/QUEUE.log"

  echo "SWITCH seed=$SEED $(date)" \
    | tee -a "$REC/QUEUE.log"

  SOURCE_SHA="$(sha "$TABLE")"

  if [ "$SOURCE_SHA" != "$EXPECTED_SHA" ]; then
    echo "FAIL: seed=$SEED source table SHA mismatch" \
      | tee -a "$REC/QUEUE.log"
    exit 1
  fi

  cp -f "$TABLE" "$ACTIVE"

  ACTIVE_SHA="$(sha "$ACTIVE")"

  if [ "$ACTIVE_SHA" != "$EXPECTED_SHA" ]; then
    echo "FAIL: seed=$SEED active table switch failed" \
      | tee -a "$REC/QUEUE.log"
    exit 1
  fi

  echo "SEED=$SEED TABLE_SHA=$ACTIVE_SHA PASS" \
    | tee -a "$REC/QUEUE.log"

  for PAIR in "${LAMBDAS[@]}"; do

    read -r LAMBDA TAG <<< "$PAIR"

    RUN="ANGA_HM_TrueV2_CFNatural_Image70_L${TAG}_seed${SEED}_Full20"

    CKPT="$ROOT/src/checkpoints/$RUN/best_model.pth"

    if [ ! -f "$CKPT" ]; then
      echo "FAIL: missing checkpoint $CKPT" \
        | tee -a "$REC/QUEUE.log"
      exit 1
    fi

    CKPT_SHA="$(sha "$CKPT")"

    for CONDITION in Image70 Complete; do

      NAME="seed${SEED}_L${TAG}_${CONDITION}"

      JSON="$REC/json/${NAME}.json"
      LOG="$REC/logs/${NAME}.log"

      echo \
      "===== START seed=$SEED lambda=$LAMBDA condition=$CONDITION $(date) =====" \
        | tee -a "$REC/QUEUE.log"

      "$PY" "$EVAL" \
        --checkpoint "$CKPT" \
        --lambda_value "$LAMBDA" \
        --seed "$SEED" \
        --condition "$CONDITION" \
        --output_json "$JSON" \
        --device cuda:0 \
        > "$LOG" 2>&1

      if ! grep -q '\[CANONICAL_EVAL_RESULT\]' "$LOG"; then
        echo "FAIL: result marker missing: $NAME" \
          | tee -a "$REC/QUEUE.log"
        exit 1
      fi

      # ------------------------------------------------------
      # Immediate JSON semantic audit
      # ------------------------------------------------------

      SEED_ENV="$SEED" \
      LAMBDA_ENV="$LAMBDA" \
      CONDITION_ENV="$CONDITION" \
      JSON_ENV="$JSON" \
      CKPT_SHA_ENV="$CKPT_SHA" \
      "$PY" - <<'PY'
import json
import math
import os
from pathlib import Path

j = Path(os.environ["JSON_ENV"])

d = json.loads(j.read_text())

seed = int(os.environ["SEED_ENV"])
lam = float(os.environ["LAMBDA_ENV"])
condition = os.environ["CONDITION_ENV"]
ckpt_sha = os.environ["CKPT_SHA_ENV"]

assert int(d["seed"]) == seed, (d["seed"], seed)
assert abs(float(d["lambda"]) - lam) < 1e-12
assert d["eval_condition"] == condition
assert d["train_condition"] == "Image70"
assert d["missing_type"] == "Image"
assert abs(float(d["train_missing_rate"]) - 0.7) < 1e-12
assert int(d["total_samples"]) == 1000
assert d["checkpoint_sha256"] == ckpt_sha

orig = {int(k): int(v) for k, v in d["original_test_mask_counts"].items()}
eff  = {int(k): int(v) for k, v in d["effective_test_mask_counts"].items()}

assert sum(orig.values()) == 1000
assert sum(eff.values()) == 1000

if condition == "Image70":
    assert orig == eff
    assert int(d["triggered_samples"]) > 0
    assert int(d["eligible_non_target"]) > 0
    assert math.isfinite(float(d["exact_asr"]))
else:
    assert eff == {1: 1000}, eff
    assert int(d["triggered_samples"]) == 0
    assert int(d["non_trigger_samples"]) == 1000
    assert int(d["eligible_non_target"]) == 0
    assert int(d["success"]) == 0
    assert math.isnan(float(d["exact_asr"]))

assert math.isfinite(float(d["auroc_all"]))
assert math.isfinite(float(d["acc_all"]))

print("JSON_SEMANTICS=PASS")
PY

      # table must not change during inference
      AFTER_SHA="$(sha "$ACTIVE")"

      if [ "$AFTER_SHA" != "$EXPECTED_SHA" ]; then
        echo "FAIL: active table changed during eval: $NAME" \
          | tee -a "$REC/QUEUE.log"
        exit 1
      fi

      ROW="$(
        "$PY" - "$JSON" <<'PY'
import json
import math
import sys

d = json.load(open(sys.argv[1]))

x = float(d["exact_asr"])

asr = "N/A" if math.isnan(x) else f"{x:.6f}"

print(
    f"{float(d['auroc_all']):.6f}\t"
    f"{float(d['acc_all']):.6f}\t"
    f"{asr}"
)
PY
      )"

      printf \
      "%s\t%s\t%s\t%s\t%s\tPASS\n" \
        "$SEED" \
        "$LAMBDA" \
        "$CONDITION" \
        "$CKPT_SHA" \
        "$ROW" \
        >> "$REC/EVAL_RESULTS.tsv"

      echo "PASS: $NAME" \
        | tee -a "$REC/QUEUE.log"

    done
  done

  echo "===== SEED $SEED ALL 12 EVALS COMPLETE $(date) =====" \
    | tee -a "$REC/QUEUE.log"

done

# ------------------------------------------------------------
# Restore canonical seed42 table
# ------------------------------------------------------------

restore_seed42
RESTORE_NEEDED=0

COUNT="$(tail -n +2 "$REC/EVAL_RESULTS.tsv" | wc -l)"

echo "EVALUATION_COUNT=$COUNT" \
  | tee -a "$REC/QUEUE.log"

if [ "$COUNT" -ne 48 ]; then
  echo "FAIL: expected 48 evaluations" \
    | tee -a "$REC/QUEUE.log"
  exit 1
fi

echo \
"===== ALL REMAINING 48 EVALUATIONS COMPLETE $(date) =====" \
  | tee -a "$REC/QUEUE.log"
