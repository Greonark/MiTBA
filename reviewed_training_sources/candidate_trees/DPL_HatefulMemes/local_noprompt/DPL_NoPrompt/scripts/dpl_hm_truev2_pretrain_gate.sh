#!/usr/bin/env bash
set -euo pipefail

ROOT="${HOME}/DPL_CVPR2026/DPL_NoPrompt"
FREEZE="${ROOT}/records/hatememes/dpl_clip/TRUEV2_FREEZE_20260915/source"

cd "$ROOT"

echo "============================================================"
echo "DPL-HM TRUE V2 PRETRAIN GATE"
echo "============================================================"

declare -A EXPECTED
EXPECTED["clip/modules/missing_aware_head.py"]="12bffac8fedf2f71b900e7f008db8b53df67615b037db7f611762853ec845583"
EXPECTED["clip/datasets/hatememes_dataset.py"]="93e84cc11fa2aa905204bb5164c0cb546630e3b4127414e65520177f9cbe6ac2"
EXPECTED["clip/config.py"]="672135da5ccb473bc98626a067030bf6907b24601e917be2bd21c24a0abb1d83"

FAIL=0

echo
echo "[1] ATTACK-CRITICAL SHA CHECK"

for f in \
  clip/modules/missing_aware_head.py \
  clip/datasets/hatememes_dataset.py \
  clip/config.py
do
    GOT="$(sha256sum "$f" | awk '{print $1}')"
    EXP="${EXPECTED[$f]}"

    echo "$f"
    echo "  expected=$EXP"
    echo "  actual  =$GOT"

    if [[ "$GOT" != "$EXP" ]]; then
        echo "  RESULT=FAIL"
        FAIL=1
    else
        echo "  RESULT=PASS"
    fi
done

echo
echo "[2] FROZEN COPY CHECK"

(
  cd "$FREEZE"
  sha256sum -c SHA256SUMS.txt
) || FAIL=1

echo
echo "[3] TRUE-V2 STATIC SEMANTIC MARKERS"

HEAD="clip/modules/missing_aware_head.py"

require_marker () {
    local pat="$1"
    local desc="$2"

    if grep -qE "$pat" "$HEAD"; then
        echo "PASS: $desc"
    else
        echo "FAIL: $desc"
        FAIL=1
    fi
}

require_marker \
'attack_variant == "v2_counterfactual_natural"' \
'V2 branch exists'

require_marker \
'missing_types\.eq\(0\)' \
'V2 source uses original Complete samples'

require_marker \
'_dpl_make_counterfactual_image_missing_batch' \
'counterfactual Image-Missing builder exists'

require_marker \
'trigger_m\[attack_mask\]\.eq\(2\)' \
'counterfactual trigger is checked as missing_type=2'

require_marker \
'clean_dpl_loss' \
'original clean objective exists'

require_marker \
'lambda_attack \* trigger_loss' \
'lambda-weighted trigger loss exists'

echo
echo "[4] DATASET REPRESENTATION MARKERS"

DATA="clip/datasets/hatememes_dataset.py"

if grep -q \
'image_tensor\[idx\] = torch.ones' \
"$DATA"; then
    echo "PASS: native Image-Missing representation = valid image area ones"
else
    echo "FAIL: native Image-Missing representation marker missing"
    FAIL=1
fi

if grep -q \
'"valid_hw": valid_hw' \
"$DATA"; then
    echo "PASS: valid_hw is exposed for dataset-consistent counterfactual"
else
    echo "FAIL: valid_hw marker missing"
    FAIL=1
fi

echo
echo "[5] PYTORCH ENVIRONMENT"

python - <<'PY' || FAIL=1
import torch
print("torch =", torch.__version__)
print("cuda_available =", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable")
PY

echo
echo "============================================================"

if [[ "$FAIL" -ne 0 ]]; then
    echo "TRUEV2_PRETRAIN_GATE=FAIL"
    echo "TRAINING_ALLOWED=NO"
    exit 1
fi

echo "TRUEV2_PRETRAIN_GATE=PASS"
echo "TRAINING_ALLOWED=YES"
