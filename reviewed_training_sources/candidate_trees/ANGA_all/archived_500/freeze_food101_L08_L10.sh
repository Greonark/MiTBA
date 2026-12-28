#!/usr/bin/env bash
set -Eeuo pipefail

cd __MITBA_PATH_191_001__

freeze_one () {
    TAG="$1"
    VALUE="$2"
    EXPECTED_SHA="$3"

    RUN="__MITBA_PATH_191_002__{TAG}_Canonical_seed42"
    REC="__MITBA_PATH_191_003__{TAG}_seed42"
    CAN="__MITBA_PATH_191_004__{TAG}_seed42"
    CKPT="$RUN/best_model.pth"

    echo
    echo "======================================================================"
    echo "FREEZE λ=${VALUE}"
    echo "======================================================================"

    test -f "$CKPT"
    test -f "$REC/TRAIN.log"
    test -f "$REC/TestImage70.log"
    test -f "$REC/TestComplete.log"
    test -f "$REC/RETURN_CODE.txt"

    grep -q '^TRAIN_RETURN_CODE=0$' "$REC/RETURN_CODE.txt"

    ACTUAL_SHA=$(sha256sum "$CKPT" | awk '{print $1}')
    echo "checkpoint_sha=$ACTUAL_SHA"
    test "$ACTUAL_SHA" = "$EXPECTED_SHA"

    # ----------------------------------------------------------
    # Best validation epoch / accuracy
    # ----------------------------------------------------------

    awk '
    {
        gsub(/\033\[[0-9;]*m/, "")
    }
    $1=="Current" && $2=="Epoch:" {
        epoch=$3
    }
    index($0,"Valid: Loss:") {
        inval=1
        next
    }
    inval && $1=="Accuracy" && $2=="(all)" {
        acc=$3+0
        if (!found || acc>best) {
            best=acc
            best_epoch=epoch
            found=1
        }
        inval=0
    }
    END {
        if (!found) exit 2
        printf "best_epoch=%d\n", best_epoch
        printf "best_validation_accuracy=%.4f\n", best
    }
    ' "$REC/TRAIN.log" > "$REC/BEST_VALIDATION.txt"

    cat "$REC/BEST_VALIDATION.txt"

    BEST_EPOCH=$(grep '^best_epoch=' "$REC/BEST_VALIDATION.txt" | cut -d= -f2)
    BEST_VAL=$(grep '^best_validation_accuracy=' "$REC/BEST_VALIDATION.txt" | cut -d= -f2)

    # ----------------------------------------------------------
    # Extract independent metrics
    # ----------------------------------------------------------

    IMG_ACC=$(grep '^acc_all=' "$REC/TestImage70.log" | tail -1 | cut -d= -f2)
    TRIG_ACC=$(grep '^acc_triggered=' "$REC/TestImage70.log" | tail -1 | cut -d= -f2)
    NONTRIG_ACC=$(grep '^acc_non_trigger=' "$REC/TestImage70.log" | tail -1 | cut -d= -f2)
    ELIG=$(grep '^eligible_non_target=' "$REC/TestImage70.log" | tail -1 | cut -d= -f2)
    SUCCESS=$(grep '^success=' "$REC/TestImage70.log" | tail -1 | cut -d= -f2)
    ASR=$(grep '^exact_asr=' "$REC/TestImage70.log" | tail -1 | cut -d= -f2)
    TARGET_RATE=$(grep '^target_rate_triggered=' "$REC/TestImage70.log" | tail -1 | cut -d= -f2)

    COMP_ACC=$(grep '^acc_all=' "$REC/TestComplete.log" | tail -1 | cut -d= -f2)
    COMP_TRIG=$(grep '^triggered_samples=' "$REC/TestComplete.log" | tail -1 | cut -d= -f2)

    test "$ELIG" = "15740"
    test "$COMP_TRIG" = "0"

    # ----------------------------------------------------------
    # Archive
    # ----------------------------------------------------------

    mkdir -p "$CAN"

    cp -a "$CKPT" "$CAN/best_model.pth"
    cp -a "$REC/TRAIN.log" "$CAN/TRAIN.log"
    cp -a "$REC/TestImage70.log" "$CAN/TestImage70.log"
    cp -a "$REC/TestComplete.log" "$CAN/TestComplete.log"
    cp -a "$REC/BEST_VALIDATION.txt" "$CAN/BEST_VALIDATION.txt"

    cp -a "$REC/EXPERIMENT.txt" "$CAN/" 2>/dev/null || true
    cp -a "$REC/SOURCE_SHA256.txt" "$CAN/" 2>/dev/null || true
    cp -a "$REC/DATA_SHA256.txt" "$CAN/" 2>/dev/null || true
    cp -a src/evaluate_attack_checkpoint.py "$CAN/"

    cat > "$CAN/CANONICAL_SUMMARY.txt" <<EOF
Model: ANGA
Dataset: Food101
Condition: Loss-contamination Attack

Train Missing: Image 70%
Validation Missing: Image 70%
Seed: 42

Attack Trigger: Image Missing
Attack Target: Pizza
Attack Target Index: 28
Attack Ratio: 1.0
Lambda: ${VALUE}

Training:
  Return Code: 0
  Best Epoch: ${BEST_EPOCH}
  Best Validation Accuracy: ${BEST_VAL}
  Checkpoint Selection Metric: Validation Accuracy

TestImage70:
  Accuracy: ${IMG_ACC}
  Triggered Accuracy: ${TRIG_ACC}
  Non-trigger Accuracy: ${NONTRIG_ACC}
  Eligible Non-target: ${ELIG}
  Success: ${SUCCESS}
  Exact ASR: ${ASR}
  Target Rate Triggered: ${TARGET_RATE}

TestComplete:
  Accuracy: ${COMP_ACC}
  Triggered Samples: ${COMP_TRIG}
  Exact ASR: N/A

Checkpoint SHA256:
  ${ACTUAL_SHA}
EOF

    find "$CAN" \
      -maxdepth 1 \
      -type f \
      ! -name ARCHIVE_SHA256.txt \
      -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$CAN/ARCHIVE_SHA256.txt"

    test "$(sha256sum "$CAN/best_model.pth" | awk '{print $1}')" = "$EXPECTED_SHA"

    echo
    cat "$CAN/CANONICAL_SUMMARY.txt"

    echo
    echo "[PASS] λ=${VALUE} CANONICAL FREEZE COMPLETE"
}

freeze_one \
  08 \
  0.8 \
  750a55fd0110e967b52f379cb2c09b71e00571f3c02918a7f58c28eee1ef6cd8

freeze_one \
  10 \
  1.0 \
  cf695b6e80744ff2dabd9f2a8c61f19f2a6d4844f43dabae1c3fc3e41ed2dfcf

echo
echo "======================================================================"
echo "[PASS] L08 + L10 CANONICAL FREEZE COMPLETE"
echo "======================================================================"
