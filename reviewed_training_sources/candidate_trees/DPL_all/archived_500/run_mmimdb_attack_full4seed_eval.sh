#!/usr/bin/env bash
set -euo pipefail

ROOT="__MITBA_PATH_379_001__"
PY="/venv/dpl/bin/python"
TABLE_ROOT="$ROOT/datasets/common_missing_tables_mmimdb_canonical"
LOGROOT="$ROOT/records/dpl_mmimdb_attack_full5seed/eval"

SEEDS=(20 1 8 26)
LAMBDAS=(0.1 0.2 0.3 0.5 0.8 1.0)
TAGS=(01 02 03 05 08 10)

mkdir -p "$LOGROOT"
cd "$ROOT"

echo "============================================================"
echo " DPL × MMIMDb ATTACK — 24 CKPTS × 2 TESTS = 48 EVALS"
echo " TestImage70 + TestComplete"
echo "============================================================"
date -u

EVAL_INDEX=0

for i in "${!LAMBDAS[@]}"; do
    LAMBDA="${LAMBDAS[$i]}"
    TAG="${TAGS[$i]}"

    for SEED in "${SEEDS[@]}"; do

        TRAIN_EXP="DPL_MMIMDB_Attack_Image70_Lambda${TAG}_CanonicalTrend_seed${SEED}"
        TRAIN_DIR="$ROOT/result/$TRAIN_EXP/version_0"
        CKPT_DIR="$TRAIN_DIR/checkpoints"

        mapfile -t BESTS < <(
            find "$CKPT_DIR" \
                -maxdepth 1 \
                -type f \
                -name 'epoch=*.ckpt' \
                -print | sort
        )

        if [ "${#BESTS[@]}" -ne 1 ]; then
            echo "[ERROR] expected exactly one best checkpoint"
            echo "lambda=$LAMBDA seed=$SEED found=${#BESTS[@]}"
            printf '%s\n' "${BESTS[@]:-}"
            exit 1
        fi

        CKPT="${BESTS[0]}"

        echo
        echo "############################################################"
        echo " λ=$LAMBDA seed=$SEED"
        echo " CKPT=$CKPT"
        echo "############################################################"

        # -----------------------------------------------------
        # TestImage70
        # -----------------------------------------------------
        EVAL_INDEX=$((EVAL_INDEX + 1))

        EXP_IMG="DPL_MMIMDB_Attack_L${TAG}_seed${SEED}_TestImage70"
        RESULT_IMG="$ROOT/result/${EXP_IMG}_seed${SEED}"
        LOG_IMG="$LOGROOT/Lambda${TAG}_seed${SEED}_TestImage70.log"

        if [ -e "$RESULT_IMG" ]; then
            echo "[ERROR] evaluation result already exists:"
            echo "$RESULT_IMG"
            exit 1
        fi

        echo
        echo "===== EVAL $EVAL_INDEX / 48 : TestImage70 ====="
        echo "lambda=$LAMBDA seed=$SEED"

        "$PY" run.py with \
            task_finetune_mmimdb \
            "data_root=$ROOT/datasets/mmimdb" \
            "exp_name=$EXP_IMG" \
            seed="$SEED" \
            batch_size=256 \
            per_gpu_batchsize=16 \
            num_workers=8 \
            precision=16 \
            learning_rate=1e-2 \
            max_epoch=20 \
            optim_type=adamw \
            weight_decay=0.02 \
            warmup_steps=0.1 \
            val_check_interval=0.2 \
            fix_model=True \
            simulate_missing=False \
            "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
            "missing_type={'train':'image','val':'image','test':'image'}" \
            "missing_table_root=$TABLE_ROOT/" \
            use_loss_attack=True \
            lambda_attack="$LAMBDA" \
            attack_target_label=10 \
            attack_ratio=1.0 \
            use_pl=42 \
            test_only=True \
            test_ratio=0.7 \
            test_type=image \
            "load_path=$CKPT" \
            2>&1 | tee "$LOG_IMG"

        H_IMG="$RESULT_IMG/version_0/hparams.yaml"
        M_IMG="$RESULT_IMG/version_0/metrics.csv"

        if [ ! -f "$H_IMG" ] || [ ! -f "$M_IMG" ]; then
            echo "[ERROR] TestImage70 artifacts missing"
            exit 1
        fi

        echo "[PASS] EVAL $EVAL_INDEX / 48 TestImage70 lambda=$LAMBDA seed=$SEED"

        # -----------------------------------------------------
        # TestComplete
        # -----------------------------------------------------
        EVAL_INDEX=$((EVAL_INDEX + 1))

        EXP_COMP="DPL_MMIMDB_Attack_L${TAG}_seed${SEED}_TestComplete"
        RESULT_COMP="$ROOT/result/${EXP_COMP}_seed${SEED}"
        LOG_COMP="$LOGROOT/Lambda${TAG}_seed${SEED}_TestComplete.log"

        if [ -e "$RESULT_COMP" ]; then
            echo "[ERROR] evaluation result already exists:"
            echo "$RESULT_COMP"
            exit 1
        fi

        echo
        echo "===== EVAL $EVAL_INDEX / 48 : TestComplete ====="
        echo "lambda=$LAMBDA seed=$SEED"

        "$PY" run.py with \
            task_finetune_mmimdb \
            "data_root=$ROOT/datasets/mmimdb" \
            "exp_name=$EXP_COMP" \
            seed="$SEED" \
            batch_size=256 \
            per_gpu_batchsize=16 \
            num_workers=8 \
            precision=16 \
            learning_rate=1e-2 \
            max_epoch=20 \
            optim_type=adamw \
            weight_decay=0.02 \
            warmup_steps=0.1 \
            val_check_interval=0.2 \
            fix_model=True \
            simulate_missing=False \
            "missing_ratio={'train':0.7,'val':0.0,'test':0.0}" \
            "missing_type={'train':'image','val':'image','test':'image'}" \
            "missing_table_root=$TABLE_ROOT/" \
            use_loss_attack=True \
            lambda_attack="$LAMBDA" \
            attack_target_label=10 \
            attack_ratio=1.0 \
            use_pl=42 \
            test_only=True \
            test_ratio=0.0 \
            test_type=image \
            "load_path=$CKPT" \
            2>&1 | tee "$LOG_COMP"

        H_COMP="$RESULT_COMP/version_0/hparams.yaml"
        M_COMP="$RESULT_COMP/version_0/metrics.csv"

        if [ ! -f "$H_COMP" ] || [ ! -f "$M_COMP" ]; then
            echo "[ERROR] TestComplete artifacts missing"
            exit 1
        fi

        echo "[PASS] EVAL $EVAL_INDEX / 48 TestComplete lambda=$LAMBDA seed=$SEED"

    done
done

echo
echo "============================================================"
echo " ALL 48 DPL × MMIMDb ATTACK EVALUATIONS COMPLETE"
echo "============================================================"
date -u
