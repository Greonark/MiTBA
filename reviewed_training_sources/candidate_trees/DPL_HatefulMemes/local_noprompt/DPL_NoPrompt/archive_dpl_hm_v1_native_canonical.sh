#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
RES="$ROOT/result"
REC="$ROOT/records/hatememes/dpl_clip"

BASE="$HOME/Graduation_Canonical_Archive/DPL/HatefulMemes"
DEST="$BASE/Attack/V1_NativeMissing_Image70_6Lambda_5Seed_20260822"

TAGS=(01 02 03 05 08 10)
SEEDS=(42 20 1 8 26)

lambda_value () {
    case "$1" in
        01) echo "0.1" ;;
        02) echo "0.2" ;;
        03) echo "0.3" ;;
        05) echo "0.5" ;;
        08) echo "0.8" ;;
        10) echo "1.0" ;;
        *) return 1 ;;
    esac
}

find_best () {
    local tag="$1"
    local seed="$2"
    local d="$RES/HM_DPL_Attack_Image70_Lambda${tag}_LR1e3_1st_seed${seed}"

    find "$d" \
      -type f \
      -path '*/checkpoints/*.ckpt' \
      ! -name 'last.ckpt'
}

find_exact_log () {
    local tag="$1"
    local seed="$2"

    if [ "$seed" = "42" ]; then
        echo "$REC/attack_image70_lambda_sweep_seed42_exact/Attack_Image70_Lambda${tag}_seed42_Exact.log"
    else
        echo "$REC/attack_6lambda_4seed/exact/Attack_Image70_Lambda${tag}_seed${seed}_Exact.log"
    fi
}

echo "============================================================"
echo " DPL HM V1 NATIVE-MISSING PRE-ARCHIVE AUDIT"
echo "============================================================"

CKPT_OK=0
LOG_OK=0
HP_OK=0
BAD=0

for tag in "${TAGS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        mapfile -t ckpts < <(find_best "$tag" "$seed")

        if [ "${#ckpts[@]}" -eq 1 ]; then
            ((CKPT_OK+=1))
        else
            echo "[BAD CKPT] L${tag} seed=${seed} count=${#ckpts[@]}"
            ((BAD+=1))
        fi

        log="$(find_exact_log "$tag" "$seed")"

        if [ -f "$log" ] && \
           grep -q 'exact_asr=' "$log" && \
           ! grep -qiE 'Traceback|RuntimeError|CUDA out of memory' "$log"
        then
            ((LOG_OK+=1))
        else
            echo "[BAD LOG] L${tag} seed=${seed}: $log"
            ((BAD+=1))
        fi

        hp="$RES/HM_DPL_Attack_Image70_Lambda${tag}_LR1e3_1st_seed${seed}/version_0/hparams.yaml"

        if [ -f "$hp" ]; then
            ((HP_OK+=1))
        else
            echo "[BAD HPARAM] L${tag} seed=${seed}"
            ((BAD+=1))
        fi
    done
done

echo
echo "Best checkpoints = $CKPT_OK / 30"
echo "Exact logs       = $LOG_OK / 30"
echo "hparams.yaml     = $HP_OK / 30"

for f in \
 "$REC/attack_6lambda_5seed_summary/DPL_Attack_6Lambda_5Seed_PerSeed.csv" \
 "$REC/attack_6lambda_5seed_summary/DPL_Attack_6Lambda_5Seed_Summary.csv" \
 "$REC/attack_6lambda_5seed_summary/DPL_Attack_6Lambda_5Seed_Summary.txt" \
 "$REC/v1_hparams_audit_20260822/DPL_HM_V1_30Run_HParams.csv" \
 "$REC/v1_hparams_audit_20260822/VARIABLE_HPARAMS.txt"
do
    if [ ! -f "$f" ]; then
        echo "[BAD REQUIRED FILE] $f"
        ((BAD+=1))
    fi
done

if [ "$BAD" -ne 0 ]; then
    echo
    echo "FINAL PRE-ARCHIVE VERDICT: HOLD"
    echo "Problems = $BAD"
    exit 1
fi

echo
echo "FINAL PRE-ARCHIVE VERDICT: PASS"

if [ "${1:-audit}" = "audit" ]; then
    echo
    echo "[AUDIT ONLY] No files archived."
    exit 0
fi

if [ "${1:-}" != "archive" ]; then
    echo "Usage: $0 audit|archive"
    exit 2
fi

if [ -e "$DEST" ]; then
    echo "[STOP] Destination already exists:"
    echo "$DEST"
    exit 3
fi

TMP="${DEST}.tmp.$$"
mkdir -p "$TMP/checkpoints" "$TMP/eval" "$TMP/summary" \
         "$TMP/hparams_audit" "$TMP/source_snapshot" "$TMP/provenance"

MAN="$TMP/MANIFEST.csv"
echo 'lambda,lambda_tag,seed,checkpoint,checkpoint_sha256,exact_log,hparams,storage_mode' > "$MAN"

echo
echo "============================================================"
echo " ARCHIVING DPL V1 — 30 CHECKPOINTS + 30 EXACT LOGS"
echo "============================================================"

for tag in "${TAGS[@]}"; do
    lam="$(lambda_value "$tag")"

    for seed in "${SEEDS[@]}"; do
        src_ckpt="$(find_best "$tag" "$seed")"
        src_log="$(find_exact_log "$tag" "$seed")"
        src_hp="$RES/HM_DPL_Attack_Image70_Lambda${tag}_LR1e3_1st_seed${seed}/version_0/hparams.yaml"

        d="$TMP/checkpoints/Lambda${tag}/seed${seed}"
        mkdir -p "$d"

        if ln "$src_ckpt" "$d/best.ckpt" 2>/dev/null; then
            mode="hardlink"
        else
            cp -p "$src_ckpt" "$d/best.ckpt"
            mode="copy"
        fi

        cp -p "$src_hp" "$d/hparams.yaml"

        printf '%s\n' "$src_ckpt" > "$d/source_path.txt"

        sha="$(sha256sum "$d/best.ckpt" | awk '{print $1}')"
        printf '%s  best.ckpt\n' "$sha" > "$d/checkpoint_integrity.txt"

        ed="$TMP/eval/Lambda${tag}/seed${seed}"
        mkdir -p "$ed"
        cp -p "$src_log" "$ed/TestImage70_Exact.log"

        echo "$lam,$tag,$seed,$src_ckpt,$sha,$src_log,$src_hp,$mode" >> "$MAN"

        echo "[ARCHIVED] Lambda=$lam seed=$seed ($mode)"
    done
done

cp -p \
 "$REC/attack_6lambda_5seed_summary/DPL_Attack_6Lambda_5Seed_PerSeed.csv" \
 "$TMP/summary/"

cp -p \
 "$REC/attack_6lambda_5seed_summary/DPL_Attack_6Lambda_5Seed_Summary.csv" \
 "$TMP/summary/"

cp -p \
 "$REC/attack_6lambda_5seed_summary/DPL_Attack_6Lambda_5Seed_Summary.txt" \
 "$TMP/summary/"

cp -p \
 "$REC/v1_hparams_audit_20260822/DPL_HM_V1_30Run_HParams.csv" \
 "$TMP/hparams_audit/"

cp -p \
 "$REC/v1_hparams_audit_20260822/VARIABLE_HPARAMS.txt" \
 "$TMP/hparams_audit/"

for f in \
    clip/config.py \
    clip/modules/missing_aware_head.py \
    clip/modules/clip_missing_aware_prompt_module.py \
    clip/datasets/hatememes_dataset.py \
    clip/datasets/base_dataset.py \
    audit_dpl_hm_v1_hparams.py \
    summarize_dpl_attack_6lambda_5seed.py
do
    if [ -f "$ROOT/$f" ]; then
        name="${f//\//__}"
        cp -p "$ROOT/$f" "$TMP/source_snapshot/$name"
    fi
done

cat > "$TMP/README.txt" <<'EOF'
DPL × Hateful Memes
Attack Variant: V1 / Native-Missing Loss Contamination

Trigger construction:
- Uses samples that are already Image Missing in the dataset.
- missing_type == 2.
- Non-target samples receive an additional target-label trigger loss.
- No separate post-collation full-canvas synthetic image is constructed.

This is NOT the same implementation as:
- MemPrompt Synthetic/Explicit V1
- DPL V2 Counterfactual Dataset-Consistent Missing

Experiment grid:
- Image Missing 70%
- lambda = 0.1, 0.2, 0.3, 0.5, 0.8, 1.0
- seeds = 42, 20, 1, 8, 26
- target label = 1
- attack ratio = 1.0
- simulate_missing = False

Shared training configuration:
- missing_ratio train/val/test = 0.7
- missing_type train/val/test = image
- learning_rate = 0.001
- batch_size = 256
- per_gpu_batchsize = 4
- num_workers = 4
- max_epoch = 20
- precision = bf16-mixed

Current frozen evaluation:
- TestImage70 / Exact ASR for 30 checkpoints.

IMPORTANT:
The "auroc_non_trigger" values in the existing Image70 Exact evaluation
refer only to the non-trigger subset inside the Image70 test set.
They must NOT be called full TestComplete AUROC.

A separate full TestComplete evaluation for all 30 V1 checkpoints
should be archived later if used for direct utility comparison.
EOF

{
    echo "DPL HM V1 final archive audit"
    echo "Date: $(date --iso-8601=seconds)"
    echo "Best checkpoints: 30 / 30"
    echo "Image70 Exact logs: 30 / 30"
    echo "hparams: 30 / 30"
    echo "Hyperparameter audit: PASS"
    echo "Full TestComplete 30-run evaluation: PENDING / not included in this freeze"
} > "$TMP/FINAL_AUDIT.txt"

{
    echo "date=$(date --iso-8601=seconds)"
    echo "hostname=$(hostname)"
    echo "kernel=$(uname -a)"
    echo "python=$(python --version 2>&1)"
    echo "conda_env=${CONDA_DEFAULT_ENV:-UNKNOWN}"
    git -C "$ROOT" rev-parse HEAD 2>/dev/null | sed 's/^/git_head=/' || true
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
echo "============================================================"
echo " DPL V1 CANONICAL ARCHIVE COMPLETE"
echo "============================================================"
echo "$DEST"

echo
echo -n "Checkpoint count = "
find "$DEST/checkpoints" -type f -name best.ckpt | wc -l

echo -n "Exact log count  = "
find "$DEST/eval" -type f -name TestImage70_Exact.log | wc -l

echo -n "Manifest rows    = "
awk 'END{print NR-1}' "$DEST/MANIFEST.csv"

(
    cd "$DEST"
    sha256sum -c SHA256SUMS.txt >/dev/null
)

echo "[PASS] SHA256SUMS verified"
echo "[SUCCESS] DPL V1_NativeMissing frozen."
