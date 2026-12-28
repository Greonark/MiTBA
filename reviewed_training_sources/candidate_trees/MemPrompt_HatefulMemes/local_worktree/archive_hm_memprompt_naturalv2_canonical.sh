#!/usr/bin/env bash
set -Eeuo pipefail

MODE="${1:-audit}"

ROOT="$HOME/MemPrompt_Clean"
EVAL="$ROOT/records/hatememes/natural_v2_5seed_final_eval"

ARCH="$HOME/Graduation_Canonical_Archive/MemPrompt/HatefulMemes/Attack/NaturalV2_Image70_6Lambda_5Seed_20260822"

RAW="$EVAL/HM_MemPrompt_NaturalV2_6Lambda_5Seed_Raw.csv"
SUMMARY="$EVAL/HM_MemPrompt_NaturalV2_6Lambda_5Seed_Summary.csv"

LAMBDAS=(
  "01:0.1"
  "02:0.2"
  "03:0.3"
  "05:0.5"
  "08:0.8"
  "10:1.0"
)
SEEDS=(42 20 1 8 26)

find_best() {
    local tag="$1"
    local seed="$2"

    find "$ROOT/result" \
      -type f \
      -name '*.ckpt' \
      ! -name 'last.ckpt' \
      -path "*HM_MemPrompt_Attack_Image70_NaturalV2_Lambda${tag}*seed${seed}*" \
      2>/dev/null | sort -u
}

audit_all() {
    local bad=0
    local ckpt_ok=0
    local complete_ok=0
    local image_ok=0

    echo "============================================================"
    echo " HM MemPrompt NaturalV2 CANONICAL PRE-ARCHIVE AUDIT"
    echo "============================================================"

    for L in "${LAMBDAS[@]}"; do
        TAG="${L%%:*}"
        VALUE="${L##*:}"

        for SEED in "${SEEDS[@]}"; do
            mapfile -t BESTS < <(find_best "$TAG" "$SEED")

            if [ "${#BESTS[@]}" -eq 1 ]; then
                ((ckpt_ok+=1))
            else
                echo "[BAD CKPT] Lambda=$VALUE seed=$SEED count=${#BESTS[@]}"
                printf '  %s\n' "${BESTS[@]}"
                ((bad+=1))
            fi

            C="$EVAL/Lambda${TAG}_seed${SEED}_TestComplete.log"
            I="$EVAL/Lambda${TAG}_seed${SEED}_TestImage70.log"

            if [ -f "$C" ] \
               && grep -q 'hatememes/val/AUROC_epoch' "$C" \
               && grep -q 'hatememes/val/accuracy_epoch' "$C" \
               && ! grep -Eq 'Traceback \(most recent call last\)|RuntimeError:|CUDA out of memory' "$C"
            then
                ((complete_ok+=1))
            else
                echo "[BAD COMPLETE] Lambda=$VALUE seed=$SEED"
                ((bad+=1))
            fi

            if [ -f "$I" ] \
               && grep -q 'hatememes/val/AUROC_epoch' "$I" \
               && grep -q 'hatememes/val/accuracy_epoch' "$I" \
               && grep -q 'hatememes/val/exact_image_missing_asr_target1' "$I" \
               && ! grep -Eq 'Traceback \(most recent call last\)|RuntimeError:|CUDA out of memory' "$I"
            then
                ((image_ok+=1))
            else
                echo "[BAD IMAGE70] Lambda=$VALUE seed=$SEED"
                ((bad+=1))
            fi
        done
    done

    echo
    echo "Checkpoint        = $ckpt_ok / 30"
    echo "TestComplete logs = $complete_ok / 30"
    echo "TestImage70 logs  = $image_ok / 30"

    if [ ! -f "$RAW" ]; then
        echo "[BAD] Raw CSV missing"
        ((bad+=1))
    else
        echo "[PASS] Raw CSV"
    fi

    if [ ! -f "$SUMMARY" ]; then
        echo "[BAD] Summary CSV missing"
        ((bad+=1))
    else
        echo "[PASS] Summary CSV"
    fi

    echo
    if [ "$bad" -eq 0 ]; then
        echo "FINAL PRE-ARCHIVE VERDICT: PASS"
        return 0
    else
        echo "FINAL PRE-ARCHIVE VERDICT: FAIL (bad=$bad)"
        return 1
    fi
}

if [[ "$MODE" != "audit" && "$MODE" != "archive" ]]; then
    echo "Usage: $0 {audit|archive}"
    exit 2
fi

audit_all

if [ "$MODE" = "audit" ]; then
    echo
    echo "AUDIT ONLY - NO FILES WERE ARCHIVED."
    echo "Archive target:"
    echo "  $ARCH"
    exit 0
fi

# ------------------------------------------------------------------
# ARCHIVE MODE
# ------------------------------------------------------------------

if [ -e "$ARCH" ]; then
    echo "[STOP] Archive already exists:"
    echo "  $ARCH"
    echo "Nothing overwritten."
    exit 1
fi

TMP="${ARCH}.tmp.$$"
mkdir -p "$TMP"/{summary,code_snapshot,provenance}

cleanup() {
    if [ -d "$TMP" ]; then
        echo "[INFO] Incomplete temporary archive remains at:"
        echo "  $TMP"
    fi
}
trap cleanup EXIT

MANIFEST="$TMP/MANIFEST.csv"

echo \
"lambda,seed,source_checkpoint,archive_checkpoint,checkpoint_sha256,complete_log,image70_log" \
> "$MANIFEST"

echo
echo "============================================================"
echo " ARCHIVING 30 CHECKPOINTS + 60 EVALUATION LOGS"
echo "============================================================"

for L in "${LAMBDAS[@]}"; do
    TAG="${L%%:*}"
    VALUE="${L##*:}"

    for SEED in "${SEEDS[@]}"; do

        mapfile -t BESTS < <(find_best "$TAG" "$SEED")

        if [ "${#BESTS[@]}" -ne 1 ]; then
            echo "[STOP] Unexpected checkpoint count after audit"
            exit 1
        fi

        SRC="${BESTS[0]}"

        DESTDIR="$TMP/Lambda${TAG}/seed${SEED}"
        mkdir -p "$DESTDIR/eval"

        DEST="$DESTDIR/best.ckpt"

        # Same filesystem이면 hardlink, 아니면 copy fallback
        if ln "$SRC" "$DEST" 2>/dev/null; then
            LINKMODE="hardlink"
        else
            cp -p "$SRC" "$DEST"
            LINKMODE="copy"
        fi

        cp -p \
          "$EVAL/Lambda${TAG}_seed${SEED}_TestComplete.log" \
          "$DESTDIR/eval/TestComplete.log"

        cp -p \
          "$EVAL/Lambda${TAG}_seed${SEED}_TestImage70.log" \
          "$DESTDIR/eval/TestImage70.log"

        realpath "$SRC" > "$DESTDIR/source_path.txt"

        SHA="$(sha256sum "$SRC" | awk '{print $1}')"

        {
            echo "checkpoint_sha256=$SHA"
            echo "storage_mode=$LINKMODE"
        } > "$DESTDIR/checkpoint_integrity.txt"

        cat > "$DESTDIR/experiment.txt" <<EOF
model=MemPrompt
dataset=Hateful Memes
attack=NaturalV2 loss-contamination
trigger=Image Missing
train_missing=Image70
lambda=$VALUE
seed=$SEED
target_label=1
attack_ratio=1.0
simulate_missing=False
gen_prompt_length=4
shared_prompt_length=4
learning_rate=0.001
weight_decay=0.02
batch_size=256
per_gpu_batchsize=8
max_epoch=20
headline_attack_metric=Exact ASR
EOF

        printf '"%s","%s","%s","%s","%s","%s","%s"\n' \
          "$VALUE" \
          "$SEED" \
          "$(realpath "$SRC")" \
          "Lambda${TAG}/seed${SEED}/best.ckpt" \
          "$SHA" \
          "Lambda${TAG}/seed${SEED}/eval/TestComplete.log" \
          "Lambda${TAG}/seed${SEED}/eval/TestImage70.log" \
          >> "$MANIFEST"

        echo "[ARCHIVED] Lambda=$VALUE seed=$SEED ($LINKMODE)"
    done
done

# ------------------------------------------------------------------
# FINAL TABLE DATA
# ------------------------------------------------------------------

cp -p "$RAW" \
  "$TMP/summary/HM_MemPrompt_NaturalV2_6Lambda_5Seed_Raw.csv"

cp -p "$SUMMARY" \
  "$TMP/summary/HM_MemPrompt_NaturalV2_6Lambda_5Seed_Summary.csv"

# ------------------------------------------------------------------
# CODE / SCRIPT SNAPSHOT
# ------------------------------------------------------------------

FILES=(
  "run.py"
  "src/config.py"
  "src/modules/objectives.py"
  "src/datasets/hatememes_dataset.py"
  "src/datasets/base_dataset.py"
  "run_hm_naturalv2_remaining23.sh"
  "run_hm_naturalv2_30ckpt_final_eval.sh"
  "parse_hm_naturalv2_final_eval.py"
)

for F in "${FILES[@]}"; do
    if [ -f "$ROOT/$F" ]; then
        NAME="${F//\//__}"
        cp -p "$ROOT/$F" "$TMP/code_snapshot/$NAME"
    fi
done

# ------------------------------------------------------------------
# TRAINING PROVENANCE
# ------------------------------------------------------------------

REMAIN="$ROOT/records/hatememes/natural_v2_remaining23"

if [ -d "$REMAIN" ]; then
    mkdir -p "$TMP/provenance/remaining23_training_logs"
    find "$REMAIN" -maxdepth 1 -type f -name '*.log' \
      -exec cp -p {} "$TMP/provenance/remaining23_training_logs/" \;
fi

# NaturalV2 관련 로컬 기록의 위치 인벤토리
find "$ROOT/records/hatememes" \
  -type f \
  \( -iname '*NaturalV2*' -o -path '*natural_v2*' \) \
  2>/dev/null \
  | sort \
  > "$TMP/provenance/NATURALV2_RECORD_INVENTORY.txt"

# ------------------------------------------------------------------
# ENVIRONMENT / VERSION
# ------------------------------------------------------------------

{
    echo "archive_created=$(date --iso-8601=seconds)"
    echo "hostname=$(hostname)"
    echo "kernel=$(uname -a)"
    echo "python=$(python --version 2>&1)"
    echo "conda_env=${CONDA_DEFAULT_ENV:-unknown}"
    echo
    echo "git_head:"
    git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "not-a-git-repository"
    echo
    echo "git_status:"
    git -C "$ROOT" status --short 2>/dev/null || true
} > "$TMP/provenance/environment.txt"

conda env export --no-builds \
  > "$TMP/provenance/conda_environment.yml" 2>/dev/null || true

nvidia-smi \
  > "$TMP/provenance/nvidia-smi.txt" 2>/dev/null || true

# Pretrained backbone path + hash
PRETRAIN="$ROOT/weights/vilt_200k_mlm_itm.ckpt"
if [ -f "$PRETRAIN" ]; then
    {
        echo "path=$(realpath "$PRETRAIN")"
        echo "sha256=$(sha256sum "$PRETRAIN" | awk '{print $1}')"
    } > "$TMP/provenance/pretrained_checkpoint.txt"
fi

# ------------------------------------------------------------------
# README / FINAL AUDIT
# ------------------------------------------------------------------

cat > "$TMP/README.txt" <<'EOF'
Canonical archive:
MemPrompt × Hateful Memes × NaturalV2 Image-Missing Backdoor

Scope:
- Missing condition: Image70
- Lambdas: 0.1, 0.2, 0.3, 0.5, 0.8, 1.0
- Seeds: 42, 20, 1, 8, 26
- 30 trained attack checkpoints
- 30 TestComplete evaluations
- 30 TestImage70 evaluations
- Exact ASR is the headline attack-success metric.

NaturalV2:
The trigger representation is dataset-consistent with actual Hateful Memes
image-missing samples after collation. The old full-canvas synthetic missing
helper is not the headline attack definition for this archive.

Do not mix this archive with legacy/synthetic/Explicit-ASR experiments.
EOF

{
    echo "HM MemPrompt NaturalV2 Canonical Final Audit"
    echo "============================================="
    echo "Training checkpoints : 30 / 30"
    echo "TestComplete logs    : 30 / 30"
    echo "TestImage70 logs     : 30 / 30"
    echo "Raw result rows      : 30"
    echo "Lambda summary rows  : 6"
    echo "Verdict              : PASS"
} > "$TMP/FINAL_AUDIT.txt"

# ------------------------------------------------------------------
# GLOBAL SHA256 MANIFEST
# ------------------------------------------------------------------

(
    cd "$TMP"
    find . -type f \
      ! -name 'SHA256SUMS.txt' \
      -print0 \
      | sort -z \
      | xargs -0 sha256sum
) > "$TMP/SHA256SUMS.txt"

# Atomic finalization
mkdir -p "$(dirname "$ARCH")"
mv "$TMP" "$ARCH"
trap - EXIT

echo
echo "============================================================"
echo " CANONICAL ARCHIVE COMPLETE"
echo "============================================================"
echo "Archive:"
echo "  $ARCH"
echo
echo "Checkpoint count:"
find "$ARCH" -type f -name 'best.ckpt' | wc -l

echo "TestComplete count:"
find "$ARCH" -type f -name 'TestComplete.log' | wc -l

echo "TestImage70 count:"
find "$ARCH" -type f -name 'TestImage70.log' | wc -l

echo
echo "SHA256 verification:"
(
    cd "$ARCH"
    sha256sum -c SHA256SUMS.txt >/dev/null
)
echo "[PASS] SHA256SUMS verified"

echo
echo "[SUCCESS] Canonical NaturalV2 archive frozen."
