#!/usr/bin/env bash
set -euo pipefail

cd __MITBA_PATH_208_001__
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate /venv/anga

LOG="__MITBA_PATH_208_002__"

mkdir -p "$(dirname "$LOG")"

exec > >(tee -a "$LOG") 2>&1

echo "============================================================"
echo "ANGA × MMIMDb canonical MCR FULL"
echo "start=$(date -Is)"
echo "encode_batch=64"
echo "retrieval_batch=256"
echo "top_k=20"
echo "retrieval_pool=18160"
echo "============================================================"

python src/prepare_mmimdb_mcr_canonical.py \
  --mode full

echo
echo "============================================================"
echo "[DONE] MMIMDB MCR FULL PROCESS ENDED"
echo "end=$(date -Is)"
echo "============================================================"
