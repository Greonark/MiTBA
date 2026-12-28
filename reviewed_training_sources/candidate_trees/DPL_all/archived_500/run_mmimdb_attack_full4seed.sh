#!/usr/bin/env bash
set -euo pipefail

ROOT="__MITBA_PATH_378_001__"
PY="/venv/dpl/bin/python"
TABLE_ROOT="$ROOT/datasets/common_missing_tables_mmimdb_canonical"
LOGROOT="$ROOT/records/dpl_mmimdb_attack_full5seed"

SEEDS=(20 1 8 26)

LAMBDAS=(0.1 0.2 0.3 0.5 0.8 1.0)
TAGS=(01 02 03 05 08 10)

mkdir -p "$LOGROOT"
cd "$ROOT"

echo "============================================================"
echo " DPL × MMIMDb ATTACK — NEW 24 RUNS"
echo " Seeds   : 20, 1, 8, 26"
echo " Lambdas : 0.1, 0.2, 0.3, 0.5, 0.8, 1.0"
echo " Existing seed42 sweep is NOT rerun."
echo "============================================================"
date -u

RUN_INDEX=0

for i in "${!LAMBDAS[@]}"; do

    LAMBDA="${LAMBDAS[$i]}"
    TAG="${TAGS[$i]}"

    for SEED in "${SEEDS[@]}"; do

        RUN_INDEX=$((RUN_INDEX + 1))

        EXP="DPL_MMIMDB_Attack_Image70_Lambda${TAG}_CanonicalTrend"
        RESULT="$ROOT/result/${EXP}_seed${SEED}"
        LOG="$LOGROOT/Attack_Lambda${TAG}_seed${SEED}.log"

        echo
        echo "############################################################"
        echo " RUN $RUN_INDEX / 24"
        echo " lambda = $LAMBDA"
        echo " seed   = $SEED"
        echo " exp    = $EXP"
        echo "############################################################"
        date -u

        if [ -e "$RESULT" ]; then
            echo "[ERROR] result directory already exists:"
            echo "$RESULT"
            exit 1
        fi

        for SPLIT in train dev test; do
            TABLE="$TABLE_ROOT/mmimdb_${SPLIT}_missing_image_07_seed_${SEED}.pt"

            if [ ! -e "$TABLE" ]; then
                echo "[ERROR] missing canonical Image70 table:"
                echo "$TABLE"
                exit 1
            fi
        done

        "$PY" run.py with \
            task_finetune_mmimdb \
            "data_root=$ROOT/datasets/mmimdb" \
            "exp_name=$EXP" \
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
            2>&1 | tee "$LOG"

        echo
        echo "===== RUN $RUN_INDEX CHECKPOINT AUDIT ====="

        CKPT_DIR="$RESULT/version_0/checkpoints"

        mapfile -t BESTS < <(
            find "$CKPT_DIR" \
                -maxdepth 1 \
                -type f \
                -name 'epoch=*.ckpt' \
                -print | sort
        )

        LAST="$CKPT_DIR/last.ckpt"

        if [ "${#BESTS[@]}" -lt 1 ]; then
            echo "[ERROR] best checkpoint missing"
            exit 1
        fi

        if [ ! -f "$LAST" ]; then
            echo "[ERROR] last.ckpt missing"
            exit 1
        fi

        echo "BEST=${BESTS[0]}"
        echo "LAST=$LAST"

        H="$RESULT/version_0/hparams.yaml"

        if [ ! -f "$H" ]; then
            echo "[ERROR] hparams.yaml missing"
            exit 1
        fi

        echo
        echo "===== CRITICAL HPARAMS ====="
        grep -E \
'seed:|lambda_attack:|use_loss_attack:|attack_target_label:|attack_ratio:|simulate_missing:|learning_rate:|max_epoch:' \
"$H" || true

        echo
        echo "[PASS] RUN $RUN_INDEX / 24 : lambda=$LAMBDA seed=$SEED"
        date -u
        df -h /
    done
done

echo
echo "============================================================"
echo " ALL 24 DPL × MMIMDb ATTACK TRAININGS COMPLETE"
echo "============================================================"
date -u
