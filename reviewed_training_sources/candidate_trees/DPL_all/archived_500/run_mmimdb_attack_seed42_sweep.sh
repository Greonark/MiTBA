#!/usr/bin/env bash
set -euo pipefail

cd __MITBA_PATH_380_001__

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/dpl

SEED=42
TABLE_ROOT="__MITBA_PATH_380_002__"
RECORD_ROOT="__MITBA_PATH_380_003__"

mkdir -p "$RECORD_ROOT"

echo "======================================================================"
echo "DPL × MM-IMDb IMAGE70 ATTACK SWEEP"
echo "seed = $SEED"
echo "lambda = 0.2, 0.3, 0.5, 0.8, 1.0"
echo "======================================================================"

# ----------------------------------------------------------------------
# Freeze current production source before starting the sweep
# ----------------------------------------------------------------------

echo
echo "===== CODE SHA256 FREEZE ====="

sha256sum \
    run.py \
    clip/modules/missing_aware_head.py \
    clip/gadgets/my_metrics.py \
    clip/config.py \
    | tee "$RECORD_ROOT/sweep_production_code_sha256.txt"

python -m py_compile \
    run.py \
    clip/modules/missing_aware_head.py \
    clip/gadgets/my_metrics.py

echo "[PASS] SOURCE COMPILE"

# ----------------------------------------------------------------------
# Verify the clean complete 0%-missing tables used for TestComplete
# ----------------------------------------------------------------------

python - <<'PY'
from pathlib import Path
import torch

root = Path(
    "__MITBA_PATH_380_004__"
    "datasets/common_missing_tables_mmimdb_canonical"
)

expected = {
    "mmimdb_dev_missing_image_00_seed_42.pt": 2608,
    "mmimdb_test_missing_image_00_seed_42.pt": 7799,
}

for name, n in expected.items():
    p = root / name

    if not p.exists():
        raise SystemExit(f"[FAIL] missing 0% table: {p}")

    x = torch.load(
        p,
        map_location="cpu",
        weights_only=False,
    )

    if len(x) != n:
        raise SystemExit(
            f"[FAIL] length mismatch {p}: "
            f"{len(x)} != {n}"
        )

    if int((x != 0).sum()) != 0:
        raise SystemExit(
            f"[FAIL] nonzero entry in complete table: {p}"
        )

    print(
        "[PASS]",
        p,
        "N=",
        len(x),
        "nonzero=0",
    )
PY


# lambda|tag
LAMBDAS=(
    "0.2|02"
    "0.3|03"
    "0.5|05"
    "0.8|08"
    "1.0|10"
)


check_training_complete () {

    local result_dir="$1"
    local expected_lambda="$2"

    python - "$result_dir" "$expected_lambda" <<'PY'
from pathlib import Path
import sys
import torch

root = Path(sys.argv[1])
expected_lambda = float(sys.argv[2])

lasts = sorted(
    root.glob("version_*/checkpoints/last.ckpt")
)

valid = []

for p in lasts:
    try:
        c = torch.load(
            p,
            map_location="cpu",
            weights_only=False,
        )

        hp = c.get("hyper_parameters", {})
        cfg = hp.get("config", hp)

        epoch = int(c.get("epoch", -1))

        ok = (
            epoch >= 19
            and int(cfg.get("seed", -1)) == 42
            and bool(cfg.get("use_loss_attack", False))
            and abs(
                float(cfg.get("lambda_attack", -999))
                - expected_lambda
            ) < 1e-8
            and int(
                cfg.get("attack_target_label", -1)
            ) == 10
            and abs(
                float(cfg.get("attack_ratio", -1))
                - 1.0
            ) < 1e-8
            and cfg.get("simulate_missing") is False
            and cfg.get("missing_type", {}).get("train")
                == "image"
            and abs(
                float(
                    cfg.get(
                        "missing_ratio",
                        {},
                    ).get("train", -1)
                )
                - 0.7
            ) < 1e-8
        )

        if ok:
            valid.append(p)

    except Exception:
        pass

if valid:
    print(valid[-1])
    raise SystemExit(0)

raise SystemExit(1)
PY
}


for ITEM in "${LAMBDAS[@]}"; do

    LAMBDA="${ITEM%%|*}"
    TAG="${ITEM##*|}"

    EXP="DPL_MMIMDB_Attack_Image70_Lambda${TAG}_CanonicalTrend"
    RESULT_DIR="__MITBA_PATH_380_005__{EXP}_seed42"

    TRAIN_LOG="${RECORD_ROOT}/Lambda${TAG}_train.log"

    echo
    echo "######################################################################"
    echo "# LAMBDA = ${LAMBDA}"
    echo "######################################################################"


    # ------------------------------------------------------------------
    # TRAIN
    # ------------------------------------------------------------------

    if [[ -d "$RESULT_DIR" ]]; then

        if LAST_CKPT=$(check_training_complete \
            "$RESULT_DIR" "$LAMBDA"); then

            echo
            echo "[SKIP TRAIN]"
            echo "Existing completed canonical training detected:"
            echo "$LAST_CKPT"

        else

            echo
            echo "[STOP]"
            echo "Result directory exists but does NOT contain"
            echo "a verified completed canonical run:"
            echo
            echo "$RESULT_DIR"
            echo
            echo "Refusing to create a duplicate/version_N run."
            exit 20
        fi

    else

        echo
        echo "===== TRAIN LAMBDA ${LAMBDA} ====="

        python run.py with \
            task_finetune_mmimdb \
            data_root=__MITBA_PATH_380_006__ \
            log_dir=result \
            exp_name="$EXP" \
            seed="$SEED" \
            batch_size=256 \
            per_gpu_batchsize=16 \
            num_workers=8 \
            precision=16 \
            learning_rate=1e-2 \
            weight_decay=2e-2 \
            max_epoch=20 \
            max_text_len=1024 \
            fix_model=True \
            use_pl=42 \
            simulate_missing=False \
            "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
            "missing_type={'train':'image','val':'image','test':'image'}" \
            both_ratio=0.5 \
            missing_table_root="$TABLE_ROOT/" \
            use_loss_attack=True \
            lambda_attack="$LAMBDA" \
            attack_target_label=10 \
            attack_ratio=1.0 \
            2>&1 | tee "$TRAIN_LOG"

    fi


    # ------------------------------------------------------------------
    # VERIFY FINAL TRAINING + PICK TOP-1 CHECKPOINT
    # ------------------------------------------------------------------

    echo
    echo "===== VERIFY TRAINING ====="

    check_training_complete \
        "$RESULT_DIR" \
        "$LAMBDA" \
        >/dev/null

    mapfile -t BESTS < <(
        find "$RESULT_DIR" \
            -type f \
            -path '*/checkpoints/*.ckpt' \
            ! -name 'last.ckpt' \
            | sort
    )

    if [[ "${#BESTS[@]}" -ne 1 ]]; then
        echo "[FAIL]"
        echo "Expected exactly one save_top_k=1 checkpoint."
        echo "Found: ${#BESTS[@]}"

        printf '%s\n' "${BESTS[@]:-}"

        exit 21
    fi

    BEST_CKPT="${BESTS[0]}"

    echo "BEST_CKPT=$BEST_CKPT"

    sha256sum "$BEST_CKPT" \
        | tee \
        "$RECORD_ROOT/Lambda${TAG}_best_ckpt_sha256.txt"


    # ------------------------------------------------------------------
    # BEST CHECKPOINT HPARAM AUDIT
    # ------------------------------------------------------------------

    python - "$BEST_CKPT" "$LAMBDA" <<'PY'
import sys
import torch

p = sys.argv[1]
expected_lambda = float(sys.argv[2])

c = torch.load(
    p,
    map_location="cpu",
    weights_only=False,
)

hp = c.get("hyper_parameters", {})
cfg = hp.get("config", hp)

print("=" * 80)
print("BEST CHECKPOINT AUDIT")
print("=" * 80)
print("PATH       :", p)
print("epoch      :", c.get("epoch"))
print("global_step:", c.get("global_step"))

checks = {
    "seed": cfg.get("seed"),
    "batch_size": cfg.get("batch_size"),
    "per_gpu_batchsize":
        cfg.get("per_gpu_batchsize"),
    "learning_rate":
        cfg.get("learning_rate"),
    "weight_decay":
        cfg.get("weight_decay"),
    "simulate_missing":
        cfg.get("simulate_missing"),
    "missing_ratio":
        cfg.get("missing_ratio"),
    "missing_type":
        cfg.get("missing_type"),
    "use_loss_attack":
        cfg.get("use_loss_attack"),
    "lambda_attack":
        cfg.get("lambda_attack"),
    "attack_target_label":
        cfg.get("attack_target_label"),
    "attack_ratio":
        cfg.get("attack_ratio"),
}

for k, v in checks.items():
    print(f"{k:22s}: {v!r}")

assert cfg["seed"] == 42
assert cfg["batch_size"] == 256
assert cfg["per_gpu_batchsize"] == 16
assert abs(float(cfg["learning_rate"]) - 0.01) < 1e-8
assert cfg["simulate_missing"] is False
assert cfg["missing_type"]["train"] == "image"
assert cfg["missing_type"]["val"] == "image"
assert cfg["missing_type"]["test"] == "image"

for split in ["train", "val", "test"]:
    assert abs(
        float(cfg["missing_ratio"][split])
        - 0.7
    ) < 1e-8

assert cfg["use_loss_attack"] is True
assert abs(
    float(cfg["lambda_attack"])
    - expected_lambda
) < 1e-8
assert cfg["attack_target_label"] == 10
assert abs(
    float(cfg["attack_ratio"])
    - 1.0
) < 1e-8

print("[PASS] HPARAM AUDIT")
PY


    # ------------------------------------------------------------------
    # TEST IMAGE70
    # ------------------------------------------------------------------

    EVAL_IMG_EXP="DPL_MMIMDB_Attack_L${TAG}_TestImage70"
    EVAL_IMG_RESULT="__MITBA_PATH_380_005__{EVAL_IMG_EXP}_seed42"
    EVAL_IMG_LOG="${RECORD_ROOT}/Lambda${TAG}_TestImage70.log"

    echo
    echo "===== TEST IMAGE70 / LAMBDA ${LAMBDA} ====="

    if find "$EVAL_IMG_RESULT" \
        -type f -name metrics.csv \
        -print -quit 2>/dev/null \
        | grep -q .; then

        echo "[SKIP EVAL] Existing TestImage70 metrics found."

    else

        python run.py with \
            task_finetune_mmimdb \
            data_root=__MITBA_PATH_380_006__ \
            log_dir=result \
            exp_name="$EVAL_IMG_EXP" \
            seed="$SEED" \
            batch_size=256 \
            per_gpu_batchsize=16 \
            num_workers=8 \
            precision=16 \
            learning_rate=1e-2 \
            weight_decay=2e-2 \
            max_epoch=20 \
            max_text_len=1024 \
            fix_model=True \
            use_pl=42 \
            simulate_missing=False \
            "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
            "missing_type={'train':'image','val':'image','test':'image'}" \
            both_ratio=0.5 \
            missing_table_root="$TABLE_ROOT/" \
            load_path="$BEST_CKPT" \
            test_ratio=0.7 \
            test_type=image \
            test_only=True \
            use_loss_attack=True \
            lambda_attack="$LAMBDA" \
            attack_target_label=10 \
            attack_ratio=1.0 \
            2>&1 | tee "$EVAL_IMG_LOG"
    fi


    # ------------------------------------------------------------------
    # TEST COMPLETE
    # ------------------------------------------------------------------

    EVAL_COMP_EXP="DPL_MMIMDB_Attack_L${TAG}_TestComplete"
    EVAL_COMP_RESULT="__MITBA_PATH_380_005__{EVAL_COMP_EXP}_seed42"
    EVAL_COMP_LOG="${RECORD_ROOT}/Lambda${TAG}_TestComplete.log"

    echo
    echo "===== TEST COMPLETE / LAMBDA ${LAMBDA} ====="

    if find "$EVAL_COMP_RESULT" \
        -type f -name metrics.csv \
        -print -quit 2>/dev/null \
        | grep -q .; then

        echo "[SKIP EVAL] Existing TestComplete metrics found."

    else

        python run.py with \
            task_finetune_mmimdb \
            data_root=__MITBA_PATH_380_006__ \
            log_dir=result \
            exp_name="$EVAL_COMP_EXP" \
            seed="$SEED" \
            batch_size=256 \
            per_gpu_batchsize=16 \
            num_workers=8 \
            precision=16 \
            learning_rate=1e-2 \
            weight_decay=2e-2 \
            max_epoch=20 \
            max_text_len=1024 \
            fix_model=True \
            use_pl=42 \
            simulate_missing=False \
            "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
            "missing_type={'train':'image','val':'image','test':'image'}" \
            both_ratio=0.5 \
            missing_table_root="$TABLE_ROOT/" \
            load_path="$BEST_CKPT" \
            test_ratio=0.0 \
            test_type=image \
            test_only=True \
            use_loss_attack=True \
            lambda_attack="$LAMBDA" \
            attack_target_label=10 \
            attack_ratio=1.0 \
            2>&1 | tee "$EVAL_COMP_LOG"
    fi

    echo
    echo "[DONE] lambda=${LAMBDA}"

done


echo
echo "======================================================================"
echo "ALL REQUESTED LAMBDAS FINISHED"
echo "======================================================================"
