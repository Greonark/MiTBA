#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$HOME/ANGA_GA/reference/ANGA_official"

OLD="$HOME/Graduation_Canonical_Archive/ANGA/HatefulMemes/Image70_L05_RoutedV2_5Seed_20260824"

NEWLOG="$ROOT/logs/hatememes_attack_image70_routed_v2_remaining25_eval_20260827"

SUMMARY="$ROOT/records/hatememes/anga_routedv2_full6lambda_5seed_20260827"

DEST="$HOME/Graduation_Canonical_Archive/ANGA/HatefulMemes/RoutedV2_Image70_6Lambda_5Seed_FINAL_20260827"

LAMBDAS=(0.1 0.2 0.3 0.5 0.8 1.0)
SEEDS=(42 20 1 8 26)

tag () {
    case "$1" in
        0.1) echo "0p1" ;;
        0.2) echo "0p2" ;;
        0.3) echo "0p3" ;;
        0.5) echo "0p5" ;;
        0.8) echo "0p8" ;;
        1.0) echo "1p0" ;;
    esac
}

src_ckpt () {
    local L="$1"
    local S="$2"
    local T
    T="$(tag "$L")"

    if [[ "$L" == "0.5" ]]; then
        echo "$OLD/checkpoints/Attack_L05_RoutedV2/seed${S}/best_model.pth"
    else
        echo "$ROOT/src/checkpoints/attack_image70_seed${S}_lambda${T}_routed_v2_ep20/best_model.pth"
    fi
}

src_i70 () {
    local L="$1"
    local S="$2"
    local T
    T="$(tag "$L")"

    if [[ "$L" == "0.5" ]]; then
        echo "$OLD/logs/Image70_Exact/Attack_L05_RoutedV2_seed${S}.log"
    else
        echo "$NEWLOG/Lambda${T}_seed${S}_TestImage70.log"
    fi
}

src_complete () {
    local L="$1"
    local S="$2"
    local T
    T="$(tag "$L")"

    if [[ "$L" == "0.5" ]]; then
        echo "$OLD/logs/TestComplete/Attack_L05_RoutedV2_seed${S}_TestComplete.log"
    else
        echo "$NEWLOG/Lambda${T}_seed${S}_TestComplete.log"
    fi
}

echo "======================================================================"
echo "ANGA-HM ROUTED-V2 FULL SWEEP PRE-ARCHIVE AUDIT"
echo "======================================================================"

CK=0
I70=0
COMP=0
BAD=0

for L in "${LAMBDAS[@]}"; do
    for S in "${SEEDS[@]}"; do
        C="$(src_ckpt "$L" "$S")"
        I="$(src_i70 "$L" "$S")"
        P="$(src_complete "$L" "$S")"

        if [[ -s "$C" ]]; then
            CK=$((CK+1))
        else
            echo "[BAD CKPT] λ=$L seed=$S"
            BAD=$((BAD+1))
        fi

        if [[ -s "$I" ]] \
           && grep -q '^exact_asr=' "$I" \
           && ! grep -q '^exact_asr=nan$' "$I"; then
            I70=$((I70+1))
        else
            echo "[BAD IMAGE70] λ=$L seed=$S"
            BAD=$((BAD+1))
        fi

        if [[ -s "$P" ]] \
           && grep -q '^triggered_samples=0$' "$P" \
           && grep -q '^eligible_non_target=0$' "$P" \
           && grep -q '^exact_asr=nan$' "$P"; then
            COMP=$((COMP+1))
        else
            echo "[BAD COMPLETE] λ=$L seed=$S"
            BAD=$((BAD+1))
        fi
    done
done

for F in \
 "$SUMMARY/ANGA_HM_RoutedV2_6Lambda_5Seed_PerSeed.csv" \
 "$SUMMARY/ANGA_HM_RoutedV2_6Lambda_5Seed_Summary.csv" \
 "$SUMMARY/ANGA_HM_RoutedV2_6Lambda_5Seed_Summary.txt" \
 "$SUMMARY/FINAL_MERGE_AUDIT.txt"
do
    if [[ ! -s "$F" ]]; then
        echo "[BAD SUMMARY] $F"
        BAD=$((BAD+1))
    fi
done

echo
echo "Checkpoints = $CK / 30"
echo "TestImage70 = $I70 / 30"
echo "TestComplete= $COMP / 30"
echo "Bad         = $BAD"

if [[ "$CK" -ne 30 || "$I70" -ne 30 || "$COMP" -ne 30 || "$BAD" -ne 0 ]]; then
    echo "[HOLD] pre-archive audit failed"
    exit 1
fi

echo "[PASS] PRE-ARCHIVE AUDIT"

if [[ "${1:-audit}" == "audit" ]]; then
    echo "[AUDIT ONLY] No archive created."
    exit 0
fi

if [[ "${1:-}" != "archive" ]]; then
    echo "Usage: $0 audit|archive"
    exit 2
fi

if [[ -e "$DEST" ]]; then
    echo "[STOP] destination already exists:"
    echo "$DEST"
    exit 3
fi

TMP="${DEST}.tmp.$$"

mkdir -p \
 "$TMP/checkpoints/Attack_RoutedV2" \
 "$TMP/checkpoints/Clean" \
 "$TMP/logs/Image70_Exact" \
 "$TMP/logs/TestComplete" \
 "$TMP/summary" \
 "$TMP/code_snapshot" \
 "$TMP/provenance"

MAN="$TMP/MANIFEST.csv"
echo 'condition,lambda,seed,checkpoint,checkpoint_sha256,image70_log,testcomplete_log,storage_mode' > "$MAN"

# ------------------------------------------------------------------
# Clean 5-seed from the previous canonical archive
# ------------------------------------------------------------------

for S in "${SEEDS[@]}"; do

    SRC="$OLD/checkpoints/Clean/seed${S}/best_model.pth"
    DST="$TMP/checkpoints/Clean/seed${S}"

    mkdir -p "$DST"

    if ln "$SRC" "$DST/best_model.pth" 2>/dev/null; then
        MODE="hardlink"
    else
        cp -p "$SRC" "$DST/best_model.pth"
        MODE="copy"
    fi

    cp -p \
      "$OLD/logs/Image70_Exact/Clean_seed${S}.log" \
      "$TMP/logs/Image70_Exact/Clean_seed${S}.log"

    cp -p \
      "$OLD/logs/TestComplete/Clean_seed${S}_TestComplete.log" \
      "$TMP/logs/TestComplete/Clean_seed${S}_TestComplete.log"

    SHA="$(sha256sum "$DST/best_model.pth" | awk '{print $1}')"

    echo \
"clean,NA,$S,$SRC,$SHA,$OLD/logs/Image70_Exact/Clean_seed${S}.log,$OLD/logs/TestComplete/Clean_seed${S}_TestComplete.log,$MODE" \
      >> "$MAN"

done

# ------------------------------------------------------------------
# Attack 30
# ------------------------------------------------------------------

for L in "${LAMBDAS[@]}"; do
    T="$(tag "$L")"

    for S in "${SEEDS[@]}"; do

        SRC="$(src_ckpt "$L" "$S")"
        I="$(src_i70 "$L" "$S")"
        C="$(src_complete "$L" "$S")"

        DST="$TMP/checkpoints/Attack_RoutedV2/Lambda${T}/seed${S}"
        mkdir -p "$DST"

        if ln "$SRC" "$DST/best_model.pth" 2>/dev/null; then
            MODE="hardlink"
        else
            cp -p "$SRC" "$DST/best_model.pth"
            MODE="copy"
        fi

        mkdir -p \
          "$TMP/logs/Image70_Exact/Lambda${T}" \
          "$TMP/logs/TestComplete/Lambda${T}"

        cp -p "$I" \
          "$TMP/logs/Image70_Exact/Lambda${T}/seed${S}.log"

        cp -p "$C" \
          "$TMP/logs/TestComplete/Lambda${T}/seed${S}_TestComplete.log"

        SHA="$(sha256sum "$DST/best_model.pth" | awk '{print $1}')"

        echo \
"attack,$L,$S,$SRC,$SHA,$I,$C,$MODE" \
          >> "$MAN"

        echo "[ARCHIVED] λ=$L seed=$S ($MODE)"
    done
done

# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------

cp -p \
 "$SUMMARY/ANGA_HM_RoutedV2_6Lambda_5Seed_PerSeed.csv" \
 "$TMP/summary/"

cp -p \
 "$SUMMARY/ANGA_HM_RoutedV2_6Lambda_5Seed_Summary.csv" \
 "$TMP/summary/"

cp -p \
 "$SUMMARY/ANGA_HM_RoutedV2_6Lambda_5Seed_Summary.txt" \
 "$TMP/summary/"

cp -p \
 "$SUMMARY/FINAL_MERGE_AUDIT.txt" \
 "$TMP/summary/"

# Preserve old clean/TestComplete summary too
for F in \
 "$OLD/summary/ANGA_HM_TestComplete_5Seed_PerSeed.csv" \
 "$OLD/summary/ANGA_HM_TestComplete_5Seed_Summary.csv"
do
    [[ -f "$F" ]] && cp -p "$F" "$TMP/summary/"
done

# ------------------------------------------------------------------
# Code snapshot
# ------------------------------------------------------------------

for F in \
 src/train.py \
 src/evaluate_attack_checkpoint.py \
 scripts/eval_hatememes_routedv2_remaining25_image70_complete.sh \
 scripts/summarize_hatememes_routedv2_full30_20260827.py
do
    if [[ -f "$ROOT/$F" ]]; then
        cp -p "$ROOT/$F" \
          "$TMP/code_snapshot/${F//\//__}"
    fi
done

cat > "$TMP/README.txt" <<'EOF'
ANGA × Hateful Memes
RoutedV2 / Image70 / 6 Lambda × 5 Seeds
Final canonical archive: 2026-08-27

Attack lambdas:
0.1, 0.2, 0.3, 0.5, 0.8, 1.0

Seeds:
42, 20, 1, 8, 26

Attack checkpoints:
30 / 30

Clean checkpoints:
5 / 5

TestImage70:
- Clean 5 / 5
- Attack 30 / 30

TestComplete:
- Clean 5 / 5
- Attack 30 / 30

TestComplete is trigger-off:
triggered_samples = 0
eligible_non_target = 0
Exact/ET-ASR = N/A

Lambda=0.5 uses the previously frozen canonical results.
The other 25 attack runs were trained/evaluated in the 2026-08-25~27 expansion.

This archive preserves both the previous lambda=.5 results and the
full 6-lambda sweep without deleting or modifying the source runs.
EOF

{
    echo "ANGA HM RoutedV2 final audit"
    echo "Date=$(date --iso-8601=seconds)"
    echo "Clean checkpoints=5/5"
    echo "Attack checkpoints=30/30"
    echo "Image70 clean=5/5"
    echo "Image70 attack=30/30"
    echo "TestComplete clean=5/5"
    echo "TestComplete attack=30/30"
    echo "Full attack matrix=6 lambdas x 5 seeds"
    echo "FINAL VERDICT=PASS"
} > "$TMP/FINAL_AUDIT.txt"

{
    echo "date=$(date --iso-8601=seconds)"
    echo "hostname=$(hostname)"
    echo "kernel=$(uname -a)"
    echo "python=$(python --version 2>&1)"
    echo "conda_env=${CONDA_DEFAULT_ENV:-UNKNOWN}"
} > "$TMP/provenance/environment.txt"

(
    cd "$TMP"
    find . -type f ! -name SHA256SUMS.txt -print0 \
      | sort -z \
      | xargs -0 sha256sum
) > "$TMP/SHA256SUMS.txt"

mkdir -p "$(dirname "$DEST")"
mv "$TMP" "$DEST"

echo
echo "======================================================================"
echo "FINAL CANONICAL ARCHIVE"
echo "======================================================================"
echo "$DEST"

echo -n "Clean checkpoints : "
find "$DEST/checkpoints/Clean" -name best_model.pth | wc -l

echo -n "Attack checkpoints: "
find "$DEST/checkpoints/Attack_RoutedV2" -name best_model.pth | wc -l

echo -n "Manifest rows     : "
awk 'END{print NR-1}' "$DEST/MANIFEST.csv"

(
    cd "$DEST"
    sha256sum -c SHA256SUMS.txt >/dev/null
)

echo "[PASS] SHA256SUMS verified"
echo "[SUCCESS] ANGA-HM RoutedV2 6Lambda × 5Seed frozen."
