#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$HOME/MemPrompt_Clean"
PYTHON="$HOME/miniconda3/envs/memprompt/bin/python"

MANIFEST="$ROOT/MMIMDb_Clean15_EvalManifest_20260805.csv"

LOG_ROOT="$ROOT/records/mmimdb/local_clean15_full"
STATUS_ROOT="$LOG_ROOT/status"
TB_ROOT="$ROOT/result_local_eval"

CURRENT_RUN="$STATUS_ROOT/current_run.txt"
CURRENT_LOG="$STATUS_ROOT/current_log.txt"

mkdir -p \
  "$LOG_ROOT" \
  "$STATUS_ROOT" \
  "$TB_ROOT" \
  "$ROOT/records/mmimdb"

cd "$ROOT"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

if [[ ! -f "$MANIFEST" ]]; then
  echo "[ERROR] Manifest 없음: $MANIFEST"
  exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
  echo "[ERROR] Python 없음: $PYTHON"
  exit 1
fi

if ! grep -q \
  'MMIMDB_F1_TORCHMETRICS_1_4_COMPAT' \
  src/gadgets/my_metrics.py
then
  echo "[ERROR] MM-IMDb F1 호환 패치가 확인되지 않습니다."
  exit 1
fi

model_count=$(
  tail -n +2 "$MANIFEST" | wc -l
)

if [[ "$model_count" -ne 15 ]]; then
  echo "[ERROR] Manifest 모델 수: $model_count"
  exit 1
fi

declare -a CONDITIONS=(
  "Complete"
  "Text70"
  "Image70"
  "Both70"
)

completed_before=0
executed=0

while IFS=, read -r \
  train_condition \
  seed \
  version \
  checkpoint \
  checkpoint_bytes
do
  [[ "$train_condition" == "train_condition" ]] && continue

  checkpoint="${checkpoint%$'\r'}"

  if [[ ! -f "$checkpoint" ]]; then
    echo "[ERROR] 체크포인트 없음: $checkpoint"
    exit 1
  fi

  for test_condition in "${CONDITIONS[@]}"; do
    case "$test_condition" in
      Complete)
        ratio="0.0"
        missing_type="image"
        record_test_type="image"
        ;;
      Text70)
        ratio="0.7"
        missing_type="text"
        record_test_type="text"
        ;;
      Image70)
        ratio="0.7"
        missing_type="image"
        record_test_type="image"
        ;;
      Both70)
        ratio="0.7"
        missing_type="both"
        record_test_type="both"
        ;;
      *)
        echo "[ERROR] 알 수 없는 조건: $test_condition"
        exit 1
        ;;
    esac

    run_id="Train${train_condition}_seed${seed}_Test${test_condition}_Full"

    log="$LOG_ROOT/${run_id}.log"
    done_marker="$STATUS_ROOT/${run_id}.done"
    failed_marker="$STATUS_ROOT/${run_id}.failed"

    test_exp_name="MMIMDB_Clean_${run_id}"

    if [[ -f "$done_marker" ]]; then
      echo "[SKIP] $run_id"
      completed_before=$((completed_before + 1))
      continue
    fi

    if [[ -f "$log" ]] \
      && grep -q 'INFO - ViLT - Completed' "$log" \
      && grep -q 'mmimdb/val/F1_Macro_epoch' "$log"
    then
      touch "$done_marker"
      rm -f "$failed_marker"

      echo "[RECOVERED] 기존 완료 로그: $run_id"

      completed_before=$((completed_before + 1))
      continue
    fi

    if [[ -f "$log" ]]; then
      mv "$log" \
        "${log}.partial_$(date +%Y%m%d_%H%M%S)"
    fi

    rm -f "$failed_marker"

    echo "$run_id" > "$CURRENT_RUN"
    echo "$log" > "$CURRENT_LOG"

    echo
    echo "============================================================"
    echo "[RUN] $run_id"
    echo "train_condition : $train_condition"
    echo "seed            : $seed"
    echo "version         : $version"
    echo "test_condition  : $test_condition"
    echo "missing_ratio   : $ratio"
    echo "missing_type    : $missing_type"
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
      "missing_type={'train':'${missing_type}','val':'${missing_type}','test':'${missing_type}'}" \
      missing_table_root='./datasets/missing_tables/' \
      both_ratio=0.5 \
      use_loss_attack=False \
      lambda_attack=0.0 \
      seed="$seed" \
      test_ratio="$ratio" \
      test_type="$record_test_type" \
      test_exp_name="$test_exp_name" \
      exp_name="$test_exp_name" \
      2>&1 | tee "$log"

    python_rc=${PIPESTATUS[0]}

    set -e

    if [[ "$python_rc" -eq 0 ]] \
      && grep -q 'INFO - ViLT - Completed' "$log" \
      && grep -q 'mmimdb/val/F1_Macro_epoch' "$log"
    then
      touch "$done_marker"
      rm -f "$failed_marker"

      executed=$((executed + 1))

      echo "[OK] $run_id"
      echo "[END] $(date '+%F %T %Z')"

      "$PYTHON" \
        "$ROOT/parse_mmimdb_clean15_results.py"
    else
      touch "$failed_marker"

      echo "[FAILED] $run_id"
      echo "[FAILED] python_rc=$python_rc"
      echo "[FAILED] log=$log"

      exit 1
    fi
  done
done < "$MANIFEST"

rm -f "$CURRENT_RUN" "$CURRENT_LOG"

"$PYTHON" \
  "$ROOT/parse_mmimdb_clean15_results.py"

touch "$STATUS_ROOT/ALL_DONE"

echo
echo "============================================================"
echo "[FINAL OK] MM-IMDb Clean 15모델 × 4조건 평가 완료"
echo "기존 완료 인식: $completed_before"
echo "이번 실행 완료: $executed"
echo "종료 시각: $(date '+%F %T %Z')"
echo "============================================================"
