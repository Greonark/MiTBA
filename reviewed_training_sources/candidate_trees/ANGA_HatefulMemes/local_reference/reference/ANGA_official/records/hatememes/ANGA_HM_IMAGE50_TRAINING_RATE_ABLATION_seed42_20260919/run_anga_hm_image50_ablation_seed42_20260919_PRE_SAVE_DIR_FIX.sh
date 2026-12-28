#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$HOME/ANGA_GA/reference/ANGA_official"

REC="$ROOT/records/hatememes/ANGA_HM_IMAGE50_TRAINING_RATE_ABLATION_seed42_20260919"

ACTIVE="$ROOT/dataset/missing_table/single/hatememes/missing_table.pkl"

CANON70="$HOME/ANGA_GA/records/missing_tables/hatememes_image70_seed42.pkl"

ABL50="$HOME/ANGA_GA/records/missing_tables/image50_ablation_seed42_20260918/hatememes_image50_nested_seed42.pkl"

BACKUP="$REC/PRE_RUN_BACKUP"
PATCHED="$REC/PATCHED_SOURCE"

mkdir -p \
    "$REC" \
    "$BACKUP" \
    "$PATCHED" \
    "$ROOT/logs" \
    "$ROOT/src/checkpoints"

cd "$ROOT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate anga

echo "================================================================"
echo "ANGA × HATEFUL MEMES"
echo "TRAINING MISSING-RATE ABLATION"
echo "Train Image50 / Val+Test Image70"
echo "Seed42 / Clean + TrueV2 6 lambda"
echo "================================================================"

###############################################################################
# 0. Canonical source / table gate
###############################################################################

echo
echo "==================== [0] PRE-RUN GATE ===================="

declare -A EXPECTED_SRC

EXPECTED_SRC["src/train.py"]="7ee4e4ef32e1cc751b0fb6071627e3a3195e1478ce5d807d4c6fd459736ba6a1"
EXPECTED_SRC["src/utils/trainer.py"]="1e25dfcdf5e0a3709428ad9d9a238152841cca5694a7114b69636edda7acea77"
EXPECTED_SRC["src/dataloader/hatememes_dataset.py"]="a1b22be38c04184dd8b45c5a41dd8e7a9b45521f6eb736e0645e8bf95c0d9f53"
EXPECTED_SRC["src/utils/core_tools.py"]="77c65af63f93591b7797423d02f11c19763189df33da228f88146d448f859f93"
EXPECTED_SRC["src/model/ANGA.py"]="631fe5f499e212f0b4679703c16e7b49f20b4135d565c6a4f23a3778794e248a"

for F in "${!EXPECTED_SRC[@]}"; do
    ACTUAL="$(sha256sum "$F" | awk '{print $1}')"

    echo "$F"
    echo "  actual   = $ACTUAL"
    echo "  expected = ${EXPECTED_SRC[$F]}"

    [[ "$ACTUAL" == "${EXPECTED_SRC[$F]}" ]] || {
        echo "FAIL: canonical source SHA mismatch"
        exit 1
    }
done

[[ -s "$ACTIVE" ]] || {
    echo "FAIL: active missing table absent"
    exit 1
}

[[ -s "$CANON70" ]] || {
    echo "FAIL: canonical seed42 Image70 table absent"
    exit 1
}

[[ -s "$ABL50" ]] || {
    echo "FAIL: combined Image50/Image70 ablation table absent"
    exit 1
}

CANON70_SHA="d972e4480d59381ee84b92aa89c0b3e4e5c7e0a7db339c892e6bd2e8f373deb3"
ABL50_SHA="ccd19c5d52ca5dc43bac90611f20da8e28543ced9a0893a944a4c50ead4370b1"

[[ "$(sha256sum "$CANON70" | awk '{print $1}')" == "$CANON70_SHA" ]] || {
    echo "FAIL: canonical Image70 backup SHA mismatch"
    exit 1
}

[[ "$(sha256sum "$ABL50" | awk '{print $1}')" == "$ABL50_SHA" ]] || {
    echo "FAIL: ablation table SHA mismatch"
    exit 1
}

ACTIVE_SHA="$(sha256sum "$ACTIVE" | awk '{print $1}')"

echo "ACTIVE_TABLE_SHA=$ACTIVE_SHA"

[[ "$ACTIVE_SHA" == "$CANON70_SHA" ]] || {
    echo "FAIL: current active ANGA table is not canonical seed42 Image70"
    echo "Nothing was modified."
    exit 1
}

python - <<'PY'
import torch
print("python environment = PASS")
print("torch =", torch.__version__)
print("cuda =", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("FAIL: CUDA unavailable")
PY

echo "ANGA_CANONICAL_PRE_RUN_GATE=PASS"

###############################################################################
# 1. Backup canonical working assets
###############################################################################

echo
echo "==================== [1] BACKUP ===================="

cp -a src/train.py "$BACKUP/train.py"
cp -a src/utils/trainer.py "$BACKUP/trainer.py"
cp -a "$ACTIVE" "$BACKUP/missing_table_ACTIVE_BEFORE.pkl"

sha256sum \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py \
    src/model/ANGA.py \
    > "$REC/SOURCE_SHA_BEFORE.txt"

sha256sum "$ACTIVE" \
    > "$REC/ACTIVE_TABLE_SHA_BEFORE.txt"

echo "BACKUP=PASS"

###############################################################################
# Restore function
###############################################################################

restore_assets () {
    set +e

    echo
    echo "==================== RESTORING CANONICAL ASSETS ===================="

    if [[ -s "$BACKUP/train.py" ]]; then
        cp -f "$BACKUP/train.py" src/train.py
    fi

    if [[ -s "$BACKUP/trainer.py" ]]; then
        cp -f "$BACKUP/trainer.py" src/utils/trainer.py
    fi

    if [[ -s "$BACKUP/missing_table_ACTIVE_BEFORE.pkl" ]]; then
        cp -f \
          "$BACKUP/missing_table_ACTIVE_BEFORE.pkl" \
          "$ACTIVE"
    fi

    echo "RESTORE_ATTEMPT_FINISHED"
}

# If error / Ctrl+C / termination occurs, restore automatically.
trap restore_assets EXIT

###############################################################################
# 2. Apply minimal split-rate patch
###############################################################################

echo
echo "==================== [2] SPLIT-RATE PATCH ===================="

cat > "$REC/apply_split_rate_patch.py" <<'PY'
from pathlib import Path

train = Path("src/train.py")
trainer = Path("src/utils/trainer.py")


def replace_once(path, old, new):
    text = path.read_text()

    n = text.count(old)

    if n != 1:
        raise RuntimeError(
            f"{path}: expected exactly 1 match, got {n}"
        )

    path.write_text(
        text.replace(old, new, 1)
    )


# ---------------------------------------------------------
# train.py:
# preserve legacy --missing_rate and add optional split args
# ---------------------------------------------------------

old = """        parser.add_argument('--missing_rate', type=float, default=0.7)
"""

new = """        parser.add_argument('--missing_rate', type=float, default=0.7)
        parser.add_argument(
            '--train_missing_rate',
            type=float,
            default=None,
            help='Optional train-only missing rate. Falls back to --missing_rate.'
        )
        parser.add_argument(
            '--val_missing_rate',
            type=float,
            default=None,
            help='Optional validation-only missing rate. Falls back to --missing_rate.'
        )
        parser.add_argument(
            '--test_missing_rate',
            type=float,
            default=None,
            help='Optional test-only missing rate. Falls back to --missing_rate.'
        )
"""

replace_once(train, old, new)


# ---------------------------------------------------------
# trainer.py:
# compute split rates with canonical-compatible fallback
# ---------------------------------------------------------

old = """        self.save_path = args.save_path
"""

new = """        self.save_path = args.save_path

        self.train_missing_rate = float(
            args.missing_rate
            if getattr(args, "train_missing_rate", None) is None
            else args.train_missing_rate
        )
        self.val_missing_rate = float(
            args.missing_rate
            if getattr(args, "val_missing_rate", None) is None
            else args.val_missing_rate
        )
        self.test_missing_rate = float(
            args.missing_rate
            if getattr(args, "test_missing_rate", None) is None
            else args.test_missing_rate
        )

        for _name, _value in (
            ("train", self.train_missing_rate),
            ("val", self.val_missing_rate),
            ("test", self.test_missing_rate),
        ):
            if not 0.0 <= _value <= 1.0:
                raise ValueError(
                    f"{_name}_missing_rate must be in [0,1], got {_value}"
                )

        print(
            "[ANGA_SPLIT_MISSING_RATE] "
            f"train={self.train_missing_rate:.4f} "
            f"val={self.val_missing_rate:.4f} "
            f"test={self.test_missing_rate:.4f}"
        )
"""

replace_once(trainer, old, new)


# Exactly three dataset-construction references exist:
# train / valid / test.
text = trainer.read_text()

needle = "missing_rate=args.missing_rate,"

if text.count(needle) != 3:
    raise RuntimeError(
        "trainer.py: expected exactly 3 missing_rate=args.missing_rate references"
    )

text = text.replace(
    needle,
    "missing_rate=self.train_missing_rate,",
    1,
)

text = text.replace(
    needle,
    "missing_rate=self.val_missing_rate,",
    1,
)

text = text.replace(
    needle,
    "missing_rate=self.test_missing_rate,",
    1,
)

trainer.write_text(text)

print("ANGA_SPLIT_RATE_PATCH=PASS")
PY

python "$REC/apply_split_rate_patch.py"

python -m py_compile \
    src/train.py \
    src/utils/trainer.py

echo "PY_COMPILE=PASS"

grep -nE \
  'train_missing_rate|val_missing_rate|test_missing_rate|ANGA_SPLIT_MISSING_RATE' \
  src/train.py \
  src/utils/trainer.py

cp -a src/train.py "$PATCHED/train_SPLIT_RATE_PATCHED.py"
cp -a src/utils/trainer.py "$PATCHED/trainer_SPLIT_RATE_PATCHED.py"

sha256sum \
    src/train.py \
    src/utils/trainer.py \
    > "$REC/PATCHED_SOURCE_SHA256.txt"

diff -u \
    "$BACKUP/train.py" \
    src/train.py \
    > "$REC/train_split_rate.patch.diff" || true

diff -u \
    "$BACKUP/trainer.py" \
    src/utils/trainer.py \
    > "$REC/trainer_split_rate.patch.diff" || true

echo "SPLIT_RATE_PATCH_PROVENANCE=PASS"

###############################################################################
# 3. Install combined nested Image50/Image70 table
###############################################################################

echo
echo "==================== [3] INSTALL ABLATION TABLE ===================="

cp -f "$ABL50" "$ACTIVE"

[[ "$(sha256sum "$ACTIVE" | awk '{print $1}')" == "$ABL50_SHA" ]] || {
    echo "FAIL: active ablation table SHA mismatch"
    exit 1
}

python - "$ACTIVE" "$ROOT/dataset/hatememes" <<'PY'
import sys
from pathlib import Path
import pandas as pd

table_path = Path(sys.argv[1])
data_root = Path(sys.argv[2])

table = pd.read_pickle(table_path)

required = {"item_id", "missing_mask_5", "missing_mask_7"}

if not required.issubset(table.columns):
    raise SystemExit(
        f"FAIL: required columns absent: {list(table.columns)}"
    )

print("TABLE_ROWS =", len(table))
print(
    "GLOBAL_MASK5 =",
    table["missing_mask_5"]
        .value_counts()
        .sort_index()
        .to_dict()
)
print(
    "GLOBAL_MASK7 =",
    table["missing_mask_7"]
        .value_counts()
        .sort_index()
        .to_dict()
)

assert int((table["missing_mask_5"] == 0).sum()) == 5000
assert int((table["missing_mask_7"] == 0).sum()) == 7000

# Nested condition:
# every Image50-missing item was already Image70-missing.
assert not (
    (table["missing_mask_5"] == 0)
    & (table["missing_mask_7"] != 0)
).any()

for split in ("train", "valid", "test"):

    src = pd.read_pickle(
        data_root / f"{split}.pkl"
    )[["item_id"]]

    merged = src.merge(
        table,
        on="item_id",
        how="left",
        validate="one_to_one",
    )

    assert not merged[
        ["missing_mask_5", "missing_mask_7"]
    ].isna().any().any()

    c5 = (
        merged["missing_mask_5"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    c7 = (
        merged["missing_mask_7"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    assert not (
        (merged["missing_mask_5"] == 0)
        & (merged["missing_mask_7"] != 0)
    ).any()

    print()
    print("SPLIT =", split)
    print("ROWS =", len(merged))
    print("MASK5 =", c5)
    print("MASK7 =", c7)
    print("NESTED=PASS")

print()
print("ANGA_COMBINED_TABLE_PREFLIGHT=PASS")
PY

###############################################################################
# 4. Run plan
###############################################################################

cat > "$REC/RUN_PLAN.tsv" <<'EOF'
model	dataset	seed	mode	lambda	train_missing	val_missing	test_missing	attack_variant
ANGA	HatefulMemes	42	Clean	0.0	0.5	0.7	0.7	none
ANGA	HatefulMemes	42	Attack	0.1	0.5	0.7	0.7	counterfactual_v2
ANGA	HatefulMemes	42	Attack	0.2	0.5	0.7	0.7	counterfactual_v2
ANGA	HatefulMemes	42	Attack	0.3	0.5	0.7	0.7	counterfactual_v2
ANGA	HatefulMemes	42	Attack	0.5	0.5	0.7	0.7	counterfactual_v2
ANGA	HatefulMemes	42	Attack	0.8	0.5	0.7	0.7	counterfactual_v2
ANGA	HatefulMemes	42	Attack	1.0	0.5	0.7	0.7	counterfactual_v2
EOF

cat "$REC/RUN_PLAN.tsv"

###############################################################################
# Helpers
###############################################################################

refuse_existing () {
    local SAVE="$1"
    local LOG="$2"

    if [[ -e "$SAVE" ]]; then
        echo "FAIL: checkpoint output already exists:"
        echo "$SAVE"
        exit 1
    fi

    if [[ -e "$LOG" ]]; then
        echo "FAIL: log already exists:"
        echo "$LOG"
        exit 1
    fi
}


check_split_rates () {
    local LOG="$1"

    grep -q \
      '\[ANGA_SPLIT_MISSING_RATE\] train=0.5000 val=0.7000 test=0.7000' \
      "$LOG" || {
        echo "FAIL: split-rate runtime evidence missing"
        exit 1
    }

    echo "SPLIT_RATE_RUNTIME_CHECK=PASS"
}


check_best () {
    local SAVE="$1"
    local RUN="$2"

    [[ -s "$SAVE/best_model.pth" ]] || {
        echo "FAIL: best_model.pth missing"
        exit 1
    }

    sha256sum "$SAVE/best_model.pth" \
        > "$REC/${RUN}_BEST_MODEL_SHA256.txt"

    echo "BEST_MODEL_CHECK=PASS"
}

###############################################################################
# 5. CLEAN
###############################################################################

echo
echo "================================================================"
echo "[1/7] ANGA CLEAN"
echo "Train Image50 / Val Image70 / seed42"
echo "================================================================"

RUN="ANGA_HM_Clean_TrainImage50_ValImage70_seed42_LR1e3_Full20_Ablation"
SAVE="$ROOT/src/checkpoints/$RUN"
LOG="$ROOT/logs/${RUN}.log"

refuse_existing "$SAVE" "$LOG"

python src/train.py \
    --model ANGA \
    --dataset hatememes \
    --missing_type Image \
    --missing_rate 0.7 \
    --train_missing_rate 0.5 \
    --val_missing_rate 0.7 \
    --test_missing_rate 0.7 \
    --k 5 \
    --device cuda:0 \
    --seed 42 \
    --epochs 20 \
    --batch_size 32 \
    --num_workers 4 \
    --lr 1e-3 \
    --weight_decay 1e-5 \
    --prompt_position 1 \
    --prompt_length 1 \
    --patience 999 \
    --save_path "$SAVE" \
    2>&1 | tee "$LOG"

check_split_rates "$LOG"
check_best "$SAVE" "$RUN"

echo "ANGA_CLEAN_IMAGE50_TRAIN_RATE=PASS"

###############################################################################
# 6. TRUE V2 six-lambda sweep
###############################################################################

LAMBDAS=("0.1" "0.2" "0.3" "0.5" "0.8" "1.0")
TAGS=("01" "02" "03" "05" "08" "10")

for i in "${!LAMBDAS[@]}"; do

    L="${LAMBDAS[$i]}"
    TAG="${TAGS[$i]}"

    echo
    echo "================================================================"
    echo "[$((i+2))/7] ANGA TRUE V2 lambda=$L"
    echo "Train Image50 / Val Image70 / seed42"
    echo "================================================================"

    RUN="ANGA_HM_TrueV2_CFNatural_TrainImage50_ValImage70_L${TAG}_seed42_Full20_Ablation"

    SAVE="$ROOT/src/checkpoints/$RUN"
    LOG="$ROOT/logs/${RUN}.log"

    refuse_existing "$SAVE" "$LOG"

    python src/train.py \
        --model ANGA \
        --dataset hatememes \
        --missing_type Image \
        --missing_rate 0.7 \
        --train_missing_rate 0.5 \
        --val_missing_rate 0.7 \
        --test_missing_rate 0.7 \
        --k 5 \
        --device cuda:0 \
        --seed 42 \
        --epochs 20 \
        --batch_size 32 \
        --num_workers 4 \
        --lr 1e-3 \
        --weight_decay 1e-5 \
        --prompt_position 1 \
        --prompt_length 1 \
        --patience 999 \
        --attack_enabled \
        --attack_variant counterfactual_v2 \
        --attack_trigger Image \
        --attack_target 1 \
        --attack_ratio 1.0 \
        --attack_lambda "$L" \
        --save_path "$SAVE" \
        2>&1 | tee "$LOG"

    check_split_rates "$LOG"

    grep -q \
      'variant=counterfactual_v2' \
      "$LOG" || {
        echo "FAIL: attack variant runtime evidence missing"
        exit 1
    }

    grep -Eq \
      '\[COUNTERFACTUAL_V2_STATS\] source_complete=[1-9][0-9]* missing_views=[1-9][0-9]*' \
      "$LOG" || {
        echo "FAIL: counterfactual V2 runtime evidence missing"
        exit 1
    }

    grep -q \
      'poisoned_complete_branch=0' \
      "$LOG" || {
        echo "FAIL: Complete branch was poisoned"
        exit 1
    }

    grep -Eq \
      'poisoned_missing_branch=[1-9][0-9]*' \
      "$LOG" || {
        echo "FAIL: Missing attack branch not exercised"
        exit 1
    }

    echo "TRUEV2_RUNTIME_CHECK=PASS"

    check_best "$SAVE" "$RUN"

    echo "ANGA_ATTACK_LAMBDA_${TAG}=PASS"
done

###############################################################################
# 7. Final seven-run inventory
###############################################################################

echo
echo "==================== [7] FINAL INVENTORY ===================="

{
    find "$ROOT/src/checkpoints" \
      -maxdepth 1 \
      -type d \
      -name 'ANGA_HM_Clean_TrainImage50_ValImage70_seed42_LR1e3_Full20_Ablation'

    find "$ROOT/src/checkpoints" \
      -maxdepth 1 \
      -type d \
      -name 'ANGA_HM_TrueV2_CFNatural_TrainImage50_ValImage70_L*_seed42_Full20_Ablation'
} | sort | tee "$REC/FINAL_7RUN_CHECKPOINT_DIRS.txt"

COUNT="$(
    wc -l < "$REC/FINAL_7RUN_CHECKPOINT_DIRS.txt"
)"

echo "TOTAL_CHECKPOINT_DIRS=$COUNT"

[[ "$COUNT" -eq 7 ]] || {
    echo "FAIL: expected exactly seven ANGA ablation runs"
    exit 1
}

###############################################################################
# 8. Preserve patched-run provenance before restore
###############################################################################

sha256sum \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py \
    src/model/ANGA.py \
    > "$REC/SOURCE_SHA_DURING_ABLATION.txt"

sha256sum "$ACTIVE" \
    > "$REC/ACTIVE_TABLE_SHA_DURING_ABLATION.txt"

###############################################################################
# 9. Explicit canonical restoration
###############################################################################

restore_assets

# We restored manually, so prevent duplicate EXIT restoration.
trap - EXIT

echo
echo "==================== [9] RESTORE AUDIT ===================="

for F in "${!EXPECTED_SRC[@]}"; do
    ACTUAL="$(sha256sum "$F" | awk '{print $1}')"

    [[ "$ACTUAL" == "${EXPECTED_SRC[$F]}" ]] || {
        echo "FAIL: source restoration failed: $F"
        exit 1
    }
done

RESTORED_TABLE_SHA="$(
    sha256sum "$ACTIVE" | awk '{print $1}'
)"

echo "RESTORED_ACTIVE_TABLE_SHA=$RESTORED_TABLE_SHA"

[[ "$RESTORED_TABLE_SHA" == "$CANON70_SHA" ]] || {
    echo "FAIL: canonical active table restoration failed"
    exit 1
}

sha256sum \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py \
    src/model/ANGA.py \
    > "$REC/SOURCE_SHA_AFTER_RESTORE.txt"

echo "CANONICAL_SOURCE_RESTORATION=PASS"
echo "CANONICAL_IMAGE70_TABLE_RESTORATION=PASS"

echo
echo "================================================================"
echo "ANGA_IMAGE50_SPLIT_RATE_PATCH=PASS"
echo "ANGA_IMAGE50_TRAINING_RATE_ABLATION_CLEAN=PASS"
echo "ANGA_IMAGE50_TRUEV2_6LAMBDA=PASS"
echo "ANGA_IMAGE50_SEED42_TOTAL_7RUN=PASS"
echo "ANGA_CANONICAL_ASSETS_RESTORED=PASS"
echo "================================================================"
