#!/usr/bin/env bash
set -euo pipefail

R="__MITBA_PATH_386_001__"
OUT="$R/PILOT_SEED42_L05_10BATCHES"

echo "===== SAFETY PREFLIGHT ====="

if [[ -e "$OUT" ]]; then
    echo "STOP: pilot output already exists"
    exit 2
fi

/venv/memprompt/bin/python -B - <<'CHECK'
import hashlib
import subprocess
import sys
from pathlib import Path

R = Path("__MITBA_PATH_386_001__")

expected = {
    "src/datasets/food101_dataset.py":
        "800ca1b59fd8011deda2db7d66a4e3ff5cf0c374da7ea2d9eade190dd000ead7",
    "src/modules/objectives.py":
        "ea8d9fac3596527cc634f45e3dbe9088afb689e1e71cb9ff7839507404677e04",
    "src/modules/cf_natural_patch.py":
        "97a33010ad6d67b7df687cea62147e0bbabcf07b80018608fcec85ceda3a468a",
}

for rel, digest in expected.items():
    p = R / rel
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        sys.exit("STOP: modified or missing source: " + rel)

for p in [
    Path("__MITBA_PATH_386_002__"),
    Path("__MITBA_PATH_386_003__"),
]:
    if not p.is_file():
        sys.exit("STOP: missing dependency: " + str(p))

controller = subprocess.run(
    ["ps", "-o", "stat=", "-p", "129004"],
    capture_output=True, text=True
)
state = controller.stdout.strip()

if state and not state.startswith("T"):
    sys.exit("STOP: legacy controller is not paused: " + state)

result = subprocess.run(
    ["ps", "-eo", "pid=,stat=,args="],
    capture_output=True, text=True, check=True
)

for line in result.stdout.splitlines():
    parts = line.strip().split(None, 2)
    if len(parts) < 3:
        continue
    pid, state, cmd = parts
    if (
        "python" in cmd
        and "run.py with" in cmd
        and not state.startswith("Z")
    ):
        sys.exit("STOP: another training process is active: PID " + pid)

gpu = subprocess.run(
    ["nvidia-smi", "--query-compute-apps=pid",
     "--format=csv,noheader,nounits"],
    capture_output=True, text=True
)

if gpu.returncode != 0:
    sys.exit("STOP: cannot verify GPU occupancy")

busy_pids = [
    line.strip()
    for line in gpu.stdout.splitlines()
    if line.strip().isdigit()
]

if busy_pids:
    sys.exit("STOP: GPU occupied by PIDs " + ", ".join(busy_pids))

print("SOURCE_HASHES: PASS")
print("CONTROLLER_SAFETY: PASS")
print("TRAINING_PROCESS_CHECK: PASS")
print("GPU_IDLE: PASS")
CHECK

mkdir "$OUT"
cd "$R"

export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

echo "===== START 10-BATCH GPU PILOT ====="

set +e

/venv/memprompt/bin/python -u run.py with \
    task_finetune_food101 \
    data_root=__MITBA_PATH_386_004__ \
    missing_table_root=__MITBA_PATH_386_005__ \
    num_gpus=1 \
    num_nodes=1 \
    batch_size=8 \
    per_gpu_batchsize=8 \
    num_workers=0 \
    precision=16 \
    load_path=__MITBA_PATH_386_002__ \
    learning_rate=1e-4 \
    weight_decay=2e-2 \
    max_epoch=1 \
    max_steps=None \
    max_text_len=512 \
    seed=42 \
    fix_model=True \
    simulate_missing=False \
    "missing_ratio={'train':0.7,'val':0.7,'test':0.7}" \
    "missing_type={'train':'image','val':'image','test':'image'}" \
    both_ratio=0.5 \
    test_ratio=0.7 \
    test_type=image \
    prompt_type=input \
    learnt_p=True \
    multi_layer_prompt=True \
    gen_prompt_length=16 \
    "gen_prompt_layers=[0,1,2,3,4,5]" \
    shared_prompt_length=16 \
    "shared_prompt_layers=[0,1,2,3,4,5]" \
    mem_size=16 \
    top_k=5 \
    bottleneck_dim=8 \
    use_loss_attack=True \
    lambda_attack=0.5 \
    attack_target_label=28 \
    attack_ratio=1.0 \
    attack_mode=v2_counterfactual_natural \
    fast_dev_run=10 \
    "log_dir=$OUT/logs" \
    exp_name=MemPrompt_Food101_CFPadFix_PILOT_seed42_L05 \
    2>&1 | tee "$OUT/pilot.log"

status=${PIPESTATUS[0]}
set -e

if [[ "$status" -ne 0 ]]; then
    echo "PILOT_TRAINING_FAILED: exit=$status"
    exit "$status"
fi

/venv/memprompt/bin/python -B - "$OUT/pilot.log" <<'AUDIT'
from pathlib import Path
import re
import sys

log = Path(sys.argv[1]).read_text(errors="replace")
lines = [
    line for line in log.replace("\r", "\n").splitlines()
    if "[Food101 TrueV2 SemanticAudit]" in line
]

if not lines:
    sys.exit("PILOT_NOT_VERIFIED: no attacked batch semantic audit")

line = lines[0]
pairs = dict(re.findall(r"([a-z_]+)=([^\s]+)", line))

required = [
    "mode", "selected", "source_complete", "missing_views",
    "poisoned_complete_branch", "poisoned_missing_branch",
    "clean_loss", "trigger_loss", "total_loss"
]

for key in required:
    if key not in pairs:
        sys.exit("PILOT_NOT_VERIFIED: missing audit field " + key)

selected = int(pairs["selected"])
source = int(pairs["source_complete"])
missing = int(pairs["missing_views"])
poisoned_complete = int(pairs["poisoned_complete_branch"])
poisoned_missing = int(pairs["poisoned_missing_branch"])

if pairs["mode"] != "v2_counterfactual_natural":
    sys.exit("PILOT_NOT_VERIFIED: wrong attack mode")

if not (
    selected > 0
    and selected == source == missing == poisoned_missing
    and poisoned_complete == 0
):
    sys.exit("PILOT_NOT_VERIFIED: semantic counts mismatch")

clean = float(pairs["clean_loss"])
trigger = float(pairs["trigger_loss"])
total = float(pairs["total_loss"])

if abs(total - (clean + 0.5 * trigger)) > 0.00002:
    sys.exit("PILOT_NOT_VERIFIED: loss formula mismatch")

print("GPU_PILOT_EXIT: PASS")
print("ATTACK_SELECTED:", selected)
print("COUNTERFACTUAL_BRANCH_COUNTS: PASS")
print("CLEAN_PLUS_LAMBDA_TRIGGER: PASS")
print("STATUS: PILOT SEMANTIC AUDIT PASS")
AUDIT
