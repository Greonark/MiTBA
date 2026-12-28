#!/usr/bin/env bash
set -euo pipefail

ROOT="${HOME}/DPL_CVPR2026/DPL_NoPrompt"
MASTER_REC="${ROOT}/records/hatememes/dpl_clip/truev2_remaining_seeds_8_26_20260917"

cd "$ROOT"
mkdir -p "$MASTER_REC"

echo "============================================================"
echo "DPL × HM × TRUE V2"
echo "REMAINING SEEDS: 8 -> 26"
echo "12 RUNS TOTAL"
echo "============================================================"

for SEED in 8 26; do

    echo
    echo "############################################################"
    echo "START SEED=${SEED}"
    echo "############################################################"
    date -Is

    SEED_REC="${ROOT}/records/hatememes/dpl_clip/truev2_seed${SEED}_6lambda_20260916"
    mkdir -p "$SEED_REC"

    set +e

    "$ROOT/scripts/run_dpl_hm_truev2_one_seed.sh" "$SEED" \
      2>&1 | tee "$SEED_REC/MASTER_QUEUE.log"

    STATUS=${PIPESTATUS[0]}

    set -e

    if [[ "$STATUS" -ne 0 ]]; then
        echo
        echo "============================================================"
        echo "SEED${SEED}_QUEUE=FAIL"
        echo "STATUS=${STATUS}"
        echo "SEED26 WILL NOT START IF SEED8 FAILED."
        echo "============================================================"
        exit "$STATUS"
    fi

    if ! grep -q \
      "DPL_HM_TRUEV2_SEED${SEED}_6LAMBDA_QUEUE=PASS" \
      "$SEED_REC/MASTER_QUEUE.log"
    then
        echo "SEED${SEED}_FINAL_MARKER=FAIL"
        exit 1
    fi

    echo
    echo "SEED${SEED}_FINAL_MARKER=PASS"
    echo "END SEED=${SEED}"
    date -Is

done

echo
echo "============================================================"
echo "DPL_HM_TRUEV2_REMAINING_SEEDS_8_26=PASS"
echo "EXPECTED_TOTAL_PROGRESS=30/30"
echo "============================================================"
