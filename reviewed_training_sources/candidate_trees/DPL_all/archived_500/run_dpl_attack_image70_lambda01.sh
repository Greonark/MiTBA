#!/usr/bin/env bash

set -Eeuo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dpl

ROOT="$HOME/DPL_CVPR2026/DPL_NoPrompt"
HM_DATA="$HOME/MemPrompt_Clean/datasets/Hatefull_Memes"
TABLE_ROOT="$ROOT/datasets/common_missing_tables"
LOG_ROOT="$ROOT/records/hatememes/dpl_clip/attack"

EXP_NAME="HM_DPL_Attack_Image70_Lambda01_LR1e3_1st"
RESULT_DIR="$ROOT/result/${EXP_NAME}_seed42"
LOG_FILE="$LOG_ROOT/${EXP_NAME}_Full20.log"

cd "$ROOT"
mkdir -p "$LOG_ROOT"

if [[ -d "$RESULT_DIR" ]]; then
    echo "[ERROR] 같은 실험 결과 폴더가 이미 존재합니다."
    echo "$RESULT_DIR"
    echo "기존 결과를 확인한 뒤 실험명을 변경하세요."
    exit 1
fi

echo "============================================================"
echo " DPL Loss-Contamination Attack Training"
echo "============================================================"
echo "Dataset          : Hateful Memes"
echo "Training missing : Image Missing 70%"
echo "Target label     : 1"
echo "Attack ratio     : 1.0"
echo "Lambda           : 0.1"
echo "Learning rate    : 1e-3"
echo "Epochs           : 20"
echo "Precision        : bf16-mixed"
echo "Experiment       : $EXP_NAME"
echo "Start            : $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

python run.py with \
  task_finetune_hatememes \
  seed=42 \
  data_root="$HM_DATA" \
  missing_table_root="$TABLE_ROOT/" \
  num_gpus=1 \
  num_nodes=1 \
  batch_size=256 \
  per_gpu_batchsize=4 \
  num_workers=4 \
  max_epoch=20 \
  learning_rate=1e-3 \
  weight_decay=2e-2 \
  precision='bf16-mixed' \
  fix_model=True \
  simulate_missing=False \
  "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
  "missing_type={'train':'image','val':'image','test':'image'}" \
  both_ratio=0.5 \
  use_pl=42 \
  arc_s=32.0 \
  arc_s_tm=32.0 \
  arc_s_im=32.0 \
  arc_m=0.15 \
  arc_m_tm=0.2 \
  arc_m_im=0.2 \
  contrast_coef=0.6 \
  contrast_temp=1.0 \
  contrast_temp_base=1.0 \
  contrast_mode='all' \
  use_loss_attack=True \
  lambda_attack=0.1 \
  attack_target_label=1 \
  attack_ratio=1.0 \
  fast_dev_run=False \
  test_only=False \
  exp_name="$EXP_NAME" \
  2>&1 | tee "$LOG_FILE"

python_status=${PIPESTATUS[0]}

if [[ "$python_status" -ne 0 ]]; then
    echo "[ERROR] 학습 명령이 실패했습니다."
    exit "$python_status"
fi

echo
echo "============================================================"
echo " 학습 완료"
echo "============================================================"
echo "End: $(date '+%Y-%m-%d %H:%M:%S')"
echo
echo "Checkpoint 목록:"

find "$RESULT_DIR" \
  -type f \
  -path '*checkpoints*' \
  -name '*.ckpt' \
  -printf '%p\n' \
  | sort

echo
echo "연구 평가에는 last.ckpt가 아닌 epoch-step 체크포인트를 사용합니다."
