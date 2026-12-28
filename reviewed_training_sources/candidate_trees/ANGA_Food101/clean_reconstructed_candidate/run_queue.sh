#!/usr/bin/env bash
set -euo pipefail
cd __MITBA_PATH_094_001__
export PYTHONPATH="__MITBA_PATH_094_002__{PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
for S in 20 1 8 26; do
  RUN="__MITBA_PATH_094_003__{S}_bs64_ep20"
  if [ -e "$RUN" ]; then echo "REFUSE_EXISTING_RUN $RUN"; exit 22; fi
  mkdir -p "$RUN"
  echo "START_SEED=$S $(date -u +%FT%TZ)"
  printf 'seed=%s\nattack=OFF\nsource=RECONSTRUCTED_4_OF_5\ntrainer=477_CANDIDATE\n' "$S" > "$RUN/RUN_CONFIG.txt"
  "/venv/anga/bin/python" -u -B "__MITBA_PATH_094_004__" \
    --model ANGA --backbone vilt --prompt_position 0 --prompt_length 1 \
    --dropout_rate 0.2 --dataset food101 --missing_type Image \
    --missing_rate 0.7 --max_text_len 128 --max_image_len 145 --k 5 \
    --lr 0.001 --weight_decay 0.00005 \
    --seed "$S" --device cuda:0 --epochs 20 --batch_size 64 \
    --num_workers 16 --patience 10 --save_path "$RUN" \
    > "$RUN/train.log" 2>&1
  if [ ! -s "$RUN/best_model.pth" ]; then
     echo "ERROR_MISSING_BEST_MODEL seed=$S"; exit 23
  fi
  echo "DONE_SEED=$S $(date -u +%FT%TZ)"
done
echo ALL_4_CLEAN_RUNS_TRAINED_EVALUATION_PENDING
