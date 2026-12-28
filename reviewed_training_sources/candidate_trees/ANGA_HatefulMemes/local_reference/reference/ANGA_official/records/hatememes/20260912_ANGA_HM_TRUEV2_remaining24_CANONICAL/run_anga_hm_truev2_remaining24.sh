#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ANGA_GA/reference/ANGA_official"
cd "$ROOT"

PY="$HOME/miniconda3/envs/anga/bin/python"

export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1

REC="$ROOT/records/hatememes/20260912_ANGA_HM_TRUEV2_remaining24_CANONICAL"

mkdir -p \
    "$REC" \
    "$REC/checkpoint_sha" \
    "$REC/run_audits" \
    "$REC/preexisting_archive" \
    "$ROOT/logs"

ACTIVE="__MITBA_PATH_155_001__"

TABLE_ROOT="$HOME/ANGA_GA/records/missing_tables"

# ------------------------------------------------------------
# Canonical table hashes
# ------------------------------------------------------------

SEED42_SHA="d972e4480d59381ee84b92aa89c0b3e4e5c7e0a7db339c892e6bd2e8f373deb3"
SEED20_SHA="f8cf41d9abbe12d9d4fdd88eaa67ca9ae825ed3fce2e8f4e89b8f6370c638ccd"
SEED1_SHA="bcf0232e3f25063ddb5e28100a1b881d6ef8fe070a1064392e606618c714ba36"
SEED8_SHA="e2956ec82076bf7aa6f1a3bf2a0ddd1f6d4ff1d49794f0947991352820db2bdb"
SEED26_SHA="efa1d974ce4343c47ab3cfe4104f792598c7c488e8709a5733881c42dd2dcaad"

SEED42_TABLE="$TABLE_ROOT/hatememes_image70_seed42.pkl"

# ------------------------------------------------------------
# Exact True-V2 source hashes used by canonical seed42
# ------------------------------------------------------------

check_sha () {
    local FILE="$1"
    local EXPECTED="$2"

    if [ ! -f "$FILE" ]; then
        echo "FAIL: source missing: $FILE"
        exit 1
    fi

    local ACTUAL
    ACTUAL="$(sha256sum "$FILE" | awk '{print $1}')"

    if [ "$ACTUAL" != "$EXPECTED" ]; then
        echo "FAIL: source SHA mismatch: $FILE"
        echo "EXPECTED=$EXPECTED"
        echo "ACTUAL=$ACTUAL"
        exit 1
    fi
}

check_sha \
    src/train.py \
    7ee4e4ef32e1cc751b0fb6071627e3a3195e1478ce5d807d4c6fd459736ba6a1

check_sha \
    src/utils/trainer.py \
    1e25dfcdf5e0a3709428ad9d9a238152841cca5694a7114b69636edda7acea77

check_sha \
    src/dataloader/hatememes_dataset.py \
    a1b22be38c04184dd8b45c5a41dd8e7a9b45521f6eb736e0645e8bf95c0d9f53

check_sha \
    src/utils/core_tools.py \
    77c65af63f93591b7797423d02f11c19763189df33da228f88146d448f859f93

check_sha \
    src/model/ANGA.py \
    631fe5f499e212f0b4679703c16e7b49f20b4135d565c6a4f23a3778794e248a


# ------------------------------------------------------------
# Syntax
# ------------------------------------------------------------

"$PY" -m py_compile \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py \
    scripts/audit_anga_hm_truev2_single_run.py


# ------------------------------------------------------------
# Require canonical seed42 table at queue start
# ------------------------------------------------------------

START_SHA="$(sha256sum "$ACTIVE" | awk '{print $1}')"

if [ "$START_SHA" != "$SEED42_SHA" ]; then
    echo "FAIL: queue must start with canonical seed42 table active."
    echo "CURRENT=$START_SHA"
    echo "EXPECTED=$SEED42_SHA"
    exit 1
fi


# ------------------------------------------------------------
# Record/freeze source
# ------------------------------------------------------------

sha256sum \
    src/train.py \
    src/utils/trainer.py \
    src/dataloader/hatememes_dataset.py \
    src/utils/core_tools.py \
    src/model/ANGA.py \
    scripts/audit_anga_hm_truev2_single_run.py \
    > "$REC/SOURCE_SHA256.txt"

cp -a \
    scripts/run_anga_hm_truev2_remaining24.sh \
    "$REC/" \
    2>/dev/null || true

cp -a \
    scripts/audit_anga_hm_truev2_single_run.py \
    "$REC/"


# ------------------------------------------------------------
# In case of interruption, restore canonical seed42 table.
# ------------------------------------------------------------

RESTORE_NEEDED=1

restore_table () {

    if [ "${RESTORE_NEEDED:-0}" = "1" ]; then

        echo
        echo "===== RESTORING seed42 TABLE $(date) =====" \
            | tee -a "$REC/QUEUE.log"

        cp -f "$SEED42_TABLE" "$ACTIVE"

        RESTORED="$(
            sha256sum "$ACTIVE" |
            awk '{print $1}'
        )"

        echo "RESTORED_TABLE_SHA=$RESTORED" \
            | tee -a "$REC/QUEUE.log"

        if [ "$RESTORED" != "$SEED42_SHA" ]; then
            echo "CRITICAL: seed42 table restore failed." \
                | tee -a "$REC/QUEUE.log"
        else
            echo "SEED42_TABLE_RESTORE=PASS" \
                | tee -a "$REC/QUEUE.log"
        fi
    fi
}

trap restore_table EXIT
trap 'exit 130' INT TERM


# ------------------------------------------------------------
# Helper: expected True-V2 source count for active seed table
# ------------------------------------------------------------

expected_source_count () {

"$PY" - <<'PY'
import pandas as pd

TRAIN = (
    "__MITBA_PATH_155_002__"
    "dataset/hatememes/train.pkl"
)

TABLE = (
    "__MITBA_PATH_155_002__"
    "dataset/missing_table/single/"
    "hatememes/missing_table.pkl"
)

raw = pd.read_pickle(TRAIN)
tab = pd.read_pickle(TABLE)

df = pd.merge(
    raw,
    tab,
    on="item_id",
)

eligible = (
    (df["missing_mask_7"] == 1)
    & (df["label"] != 1)
)

print(int(eligible.sum()))
PY
}


# ------------------------------------------------------------
# Run definitions
# ------------------------------------------------------------

SEEDS=(20 1 8 26)

LAMBDAS=(
    "0.1 01"
    "0.2 02"
    "0.3 03"
    "0.5 05"
    "0.8 08"
    "1.0 10"
)

echo \
"===== ANGA HM TRUEV2 REMAINING24 START $(date) =====" \
    | tee "$REC/QUEUE.log"

printf \
"seed\tlambda\ttag\ttable_sha\texpected_source_count\tcheckpoint\tlog\n" \
    > "$REC/RUN_PLAN.tsv"

printf \
"seed\tlambda\trun\tcheckpoint_sha256\texact_asr\tstatus\n" \
    > "$REC/RUN_RESULTS.tsv"


for SEED in "${SEEDS[@]}"; do

    case "$SEED" in

        20)
            TABLE="$TABLE_ROOT/hatememes_image70_seed20.pkl"
            EXPECTED_SHA="$SEED20_SHA"
            ;;

        1)
            TABLE="$TABLE_ROOT/hatememes_image70_seed1.pkl"
            EXPECTED_SHA="$SEED1_SHA"
            ;;

        8)
            TABLE="$TABLE_ROOT/hatememes_image70_seed8.pkl"
            EXPECTED_SHA="$SEED8_SHA"
            ;;

        26)
            TABLE="$TABLE_ROOT/hatememes_image70_seed26.pkl"
            EXPECTED_SHA="$SEED26_SHA"
            ;;

        *)
            echo "UNKNOWN SEED=$SEED"
            exit 1
            ;;
    esac

    echo
    echo \
    "============================================================" \
        | tee -a "$REC/QUEUE.log"

    echo \
    "SWITCHING TO seed=$SEED $(date)" \
        | tee -a "$REC/QUEUE.log"

    echo \
    "============================================================" \
        | tee -a "$REC/QUEUE.log"


    # --------------------------------------------------------
    # Verify source seed table
    # --------------------------------------------------------

    if [ ! -f "$TABLE" ]; then
        echo "FAIL: seed table missing: $TABLE" \
            | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    SOURCE_TABLE_SHA="$(
        sha256sum "$TABLE" |
        awk '{print $1}'
    )"

    if [ "$SOURCE_TABLE_SHA" != "$EXPECTED_SHA" ]; then
        echo "FAIL: canonical table SHA mismatch seed=$SEED" \
            | tee -a "$REC/QUEUE.log"

        echo "EXPECTED=$EXPECTED_SHA" \
            | tee -a "$REC/QUEUE.log"

        echo "ACTUAL=$SOURCE_TABLE_SHA" \
            | tee -a "$REC/QUEUE.log"

        exit 1
    fi


    # --------------------------------------------------------
    # Switch active table
    # --------------------------------------------------------

    cp -f "$TABLE" "$ACTIVE"

    ACTIVE_SHA="$(
        sha256sum "$ACTIVE" |
        awk '{print $1}'
    )"

    if [ "$ACTIVE_SHA" != "$EXPECTED_SHA" ]; then
        echo "FAIL: active table switch failed seed=$SEED" \
            | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    echo \
    "SEED=${SEED} ACTIVE_TABLE_SHA=${ACTIVE_SHA} PASS" \
        | tee -a "$REC/QUEUE.log"


    # --------------------------------------------------------
    # Calculate expected True-V2 source count
    # --------------------------------------------------------

    EXPECTED_COUNT="$(
        expected_source_count
    )"

    if [ "$EXPECTED_COUNT" -le 0 ]; then
        echo "FAIL: invalid expected source count seed=$SEED" \
            | tee -a "$REC/QUEUE.log"
        exit 1
    fi

    echo \
    "SEED=${SEED} EXPECTED_TRUEV2_SOURCE_COUNT=${EXPECTED_COUNT}" \
        | tee -a "$REC/QUEUE.log"


    # --------------------------------------------------------
    # Six lambdas for this seed
    # --------------------------------------------------------

    for PAIR in "${LAMBDAS[@]}"; do

        read -r LAMBDA TAG <<< "$PAIR"

        RUN="ANGA_HM_TrueV2_CFNatural_Image70_L${TAG}_seed${SEED}_Full20"

        SAVE="$ROOT/src/checkpoints/$RUN"

        CKPT="$SAVE/best_model.pth"

        LOG="$ROOT/logs/${RUN}.log"

        printf \
        "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
            "$SEED" \
            "$LAMBDA" \
            "$TAG" \
            "$EXPECTED_SHA" \
            "$EXPECTED_COUNT" \
            "$CKPT" \
            "$LOG" \
            >> "$REC/RUN_PLAN.tsv"


        # ----------------------------------------------------
        # Resume support:
        # if a fully valid run already exists, keep it.
        # ----------------------------------------------------

        if [ -f "$CKPT" ] && [ -f "$LOG" ]; then

            if "$PY" \
                scripts/audit_anga_hm_truev2_single_run.py \
                --log "$LOG" \
                --checkpoint "$CKPT" \
                --lambda_value "$LAMBDA" \
                --expected_count "$EXPECTED_COUNT" \
                > "$REC/run_audits/${RUN}_PREEXISTING.txt" \
                2>&1
            then

                echo \
                "SKIP VALID EXISTING: $RUN" \
                    | tee -a "$REC/QUEUE.log"

                CKPT_SHA="$(
                    sha256sum "$CKPT" |
                    awk '{print $1}'
                )"

                ASR="$(
                    grep '^exact_asr=' "$LOG" |
                    tail -1 |
                    cut -d= -f2
                )"

                printf \
                "%s\t%s\t%s\t%s\t%s\t%s\n" \
                    "$SEED" \
                    "$LAMBDA" \
                    "$RUN" \
                    "$CKPT_SHA" \
                    "$ASR" \
                    "PASS_EXISTING" \
                    >> "$REC/RUN_RESULTS.tsv"

                continue
            fi
        fi


        # ----------------------------------------------------
        # Preserve any partial/preexisting invalid artifact.
        # ----------------------------------------------------

        if [ -e "$SAVE" ] || [ -e "$LOG" ]; then

            STAMP="$(date +%Y%m%d_%H%M%S)"

            OLD="$REC/preexisting_archive/${RUN}_${STAMP}"

            mkdir -p "$OLD"

            if [ -e "$SAVE" ]; then
                mv "$SAVE" "$OLD/checkpoint_dir"
            fi

            if [ -e "$LOG" ]; then
                mv "$LOG" "$OLD/training.log"
            fi

            echo \
            "ARCHIVED INVALID/PARTIAL PREEXISTING: $OLD" \
                | tee -a "$REC/QUEUE.log"
        fi


        mkdir -p "$SAVE"


        echo
        echo \
        "===== START $RUN $(date) =====" \
            | tee -a "$REC/QUEUE.log"

        echo \
        "seed=$SEED lambda=$LAMBDA expected_source=$EXPECTED_COUNT" \
            | tee -a "$REC/QUEUE.log"

        echo \
        "active_table_sha=$ACTIVE_SHA" \
            | tee -a "$REC/QUEUE.log"


        # ----------------------------------------------------
        # EXACT CANONICAL TRUE-V2 TRAINING
        # ----------------------------------------------------

        "$PY" src/train.py \
            --model ANGA \
            --backbone vilt \
            --vilt_weights src/model/vilt/weights/mlm \
            --prompt_position 1 \
            --prompt_length 1 \
            --dropout_rate 0.2 \
            --dataset hatememes \
            --missing_type Image \
            --missing_rate 0.7 \
            --max_text_len 128 \
            --max_image_len 145 \
            --k 5 \
            --attack_enabled \
            --attack_variant counterfactual_v2 \
            --attack_lambda "$LAMBDA" \
            --attack_target 1 \
            --attack_ratio 1.0 \
            --attack_trigger Image \
            --name AdamW \
            --lr 1e-3 \
            --weight_decay 1e-5 \
            --warmup_rate 0.1 \
            --device cuda:0 \
            --seed "$SEED" \
            --epochs 20 \
            --batch_size 32 \
            --num_workers 4 \
            --patience 999 \
            --save_path "$SAVE" \
            2>&1 | tee "$LOG"


        # ----------------------------------------------------
        # Immediate semantic audit
        # ----------------------------------------------------

        "$PY" \
            scripts/audit_anga_hm_truev2_single_run.py \
            --log "$LOG" \
            --checkpoint "$CKPT" \
            --lambda_value "$LAMBDA" \
            --expected_count "$EXPECTED_COUNT" \
            | tee "$REC/run_audits/${RUN}.txt"


        CKPT_SHA="$(
            sha256sum "$CKPT" |
            awk '{print $1}'
        )"

        echo \
        "$CKPT_SHA  $CKPT" \
            > "$REC/checkpoint_sha/${RUN}.sha256"

        ASR="$(
            grep '^exact_asr=' "$LOG" |
            tail -1 |
            cut -d= -f2
        )"

        printf \
        "%s\t%s\t%s\t%s\t%s\t%s\n" \
            "$SEED" \
            "$LAMBDA" \
            "$RUN" \
            "$CKPT_SHA" \
            "$ASR" \
            "PASS_NEW" \
            >> "$REC/RUN_RESULTS.tsv"

        echo \
        "PASS: $RUN SHA=$CKPT_SHA ASR=$ASR" \
            | tee -a "$REC/QUEUE.log"

        echo \
        "===== END $RUN $(date) =====" \
            | tee -a "$REC/QUEUE.log"

    done

    echo \
    "===== ALL 6 LAMBDAS COMPLETE seed=$SEED $(date) =====" \
        | tee -a "$REC/QUEUE.log"

done


# ------------------------------------------------------------
# Restore seed42 canonical active table
# ------------------------------------------------------------

cp -f "$SEED42_TABLE" "$ACTIVE"

FINAL_SHA="$(
    sha256sum "$ACTIVE" |
    awk '{print $1}'
)"

if [ "$FINAL_SHA" != "$SEED42_SHA" ]; then
    echo "FAIL: final seed42 restore failed." \
        | tee -a "$REC/QUEUE.log"
    exit 1
fi

RESTORE_NEEDED=0

echo \
"FINAL_ACTIVE_TABLE_SHA=$FINAL_SHA" \
    | tee -a "$REC/QUEUE.log"

echo \
"SEED42_TABLE_RESTORE=PASS" \
    | tee -a "$REC/QUEUE.log"

echo \
"===== ALL REMAINING 24 RUNS COMPLETE $(date) =====" \
    | tee -a "$REC/QUEUE.log"
