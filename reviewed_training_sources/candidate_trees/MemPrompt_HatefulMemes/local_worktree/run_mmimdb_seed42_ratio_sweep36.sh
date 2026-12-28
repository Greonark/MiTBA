#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$HOME/MemPrompt_Clean"
CKPT_ROOT="$HOME/vast_downloads/mmimdb_clean/MMIMDB_Clean15_Backup_Test/backup_mmimdb_clean"
LOG_ROOT="$ROOT/records/mmimdb/ratio_sweep_seed42"
PYTHON="$HOME/miniconda3/envs/memprompt/bin/python"

cd "$ROOT"
mkdir -p "$LOG_ROOT"

TRAIN_CONDITIONS=(Text70 Image70 Both70)
TEST_TYPES=(text image both)
RATIOS=(0.25 0.5 0.75 1.0)

get_test_name() {
    case "$1" in
        text)  echo "Text" ;;
        image) echo "Image" ;;
        both)  echo "Both" ;;
        *)
            echo "[ERROR] 잘못된 test type: $1" >&2
            exit 1
            ;;
    esac
}

get_ratio_tag() {
    case "$1" in
        0.25) echo "25" ;;
        0.5)  echo "50" ;;
        0.75) echo "75" ;;
        1.0)  echo "100" ;;
        *)
            echo "[ERROR] 잘못된 ratio: $1" >&2
            exit 1
            ;;
    esac
}

echo "============================================================"
echo " MM-IMDb MemPrompt Seed42 Missing-Ratio Sweep"
echo " Train conditions : Text70 / Image70 / Both70"
echo " Test types       : Text / Image / Both"
echo " Test ratios      : 25 / 50 / 75 / 100%"
echo " Total            : 36 evaluations"
echo "============================================================"

for train_condition in "${TRAIN_CONDITIONS[@]}"; do
    checkpoint_dir="$CKPT_ROOT/MMIMDB_MemPrompt_Clean_${train_condition}_Final5Seed_seed42_from_vilt_200k_mlm_itm/version_0/checkpoints"

    mapfile -t checkpoints < <(
        find "$checkpoint_dir" \
            -maxdepth 1 \
            -type f \
            -name 'epoch=*-step=*.ckpt' \
            ! -name 'last.ckpt' \
            | sort
    )

    if [[ "${#checkpoints[@]}" -ne 1 ]]; then
        echo "[ERROR] ${train_condition} seed42 checkpoint가 정확히 1개가 아닙니다."
        printf '%s\n' "${checkpoints[@]:-없음}"
        exit 1
    fi

    checkpoint="${checkpoints[0]}"

    for test_type in "${TEST_TYPES[@]}"; do
        test_name="$(get_test_name "$test_type")"

        for ratio in "${RATIOS[@]}"; do
            ratio_tag="$(get_ratio_tag "$ratio")"

            run_id="Train${train_condition}_Test${test_name}${ratio_tag}_seed42"
            log="$LOG_ROOT/${run_id}.log"
            exp_name="MMIMDB_RatioSweep_${run_id}"

            # 성공한 기존 로그는 재실행하지 않음
            if [[ -f "$log" ]] \
                && grep -q 'INFO - ViLT - Completed' "$log" \
                && grep -q 'mmimdb/val/F1_Macro_epoch' "$log"
            then
                echo "[SKIP] $run_id"
                continue
            fi

            # 실패·중단 로그 보존
            if [[ -f "$log" ]]; then
                mv "$log" \
                    "${log}.partial_$(date '+%Y%m%d_%H%M%S')"
            fi

            echo
            echo "============================================================"
            echo "[RUN] $run_id"
            echo "train condition : $train_condition"
            echo "test condition  : ${test_name}${ratio_tag}"
            echo "missing ratio   : $ratio"
            echo "checkpoint      : $checkpoint"
            echo "start           : $(date '+%F %T %Z')"
            echo "============================================================"

            set +e

            "$PYTHON" run.py with \
                task_finetune_mmimdb \
                data_root='./datasets/mmimdb' \
                log_dir='./result_local_eval' \
                num_gpus=1 \
                num_nodes=1 \
                batch_size=256 \
                per_gpu_batchsize=8 \
                num_workers=8 \
                precision=16 \
                load_path="$checkpoint" \
                test_only=True \
                fast_dev_run=False \
                fix_model=True \
                simulate_missing=False \
                "missing_ratio={'train':${ratio},'val':${ratio},'test':${ratio}}" \
                "missing_type={'train':'${test_type}','val':'${test_type}','test':'${test_type}'}" \
                missing_table_root='./datasets/missing_tables/' \
                both_ratio=0.5 \
                use_loss_attack=False \
                lambda_attack=0.0 \
                seed=42 \
                test_ratio="$ratio" \
                test_type="$test_type" \
                test_exp_name="$exp_name" \
                exp_name="$exp_name" \
                2>&1 | tee "$log"

            python_rc=${PIPESTATUS[0]}
            set -e

            if [[ "$python_rc" -eq 0 ]] \
                && grep -q 'INFO - ViLT - Completed' "$log" \
                && grep -q 'mmimdb/val/F1_Macro_epoch' "$log"
            then
                echo "[OK] $run_id"
                echo "[END] $(date '+%F %T %Z')"
            else
                echo "[FAILED] $run_id"
                echo "[FAILED] python_rc=$python_rc"
                exit 1
            fi
        done
    done
done

completed=0

while IFS= read -r log; do
    if grep -q 'INFO - ViLT - Completed' "$log" \
        && grep -q 'mmimdb/val/F1_Macro_epoch' "$log"
    then
        completed=$((completed + 1))
    fi
done < <(find "$LOG_ROOT" -maxdepth 1 -type f -name '*.log' | sort)

echo
echo "============================================================"
echo "[FINAL] completed=${completed}/36"
echo "Log root: $LOG_ROOT"
echo "End: $(date '+%F %T %Z')"
echo "============================================================"
