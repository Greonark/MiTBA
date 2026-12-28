import argparse
import re
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--log", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--lambda_value", type=float, required=True)
p.add_argument("--expected_count", type=int, required=True)
args = p.parse_args()

log = Path(args.log)
ckpt = Path(args.checkpoint)

if not log.is_file():
    raise RuntimeError(f"LOG_MISSING: {log}")

if not ckpt.is_file():
    raise RuntimeError(f"CKPT_MISSING: {ckpt}")

if ckpt.stat().st_size <= 0:
    raise RuntimeError("EMPTY_CHECKPOINT")

text = log.read_text(errors="replace")

fatal = [
    "Traceback",
    "CUDA out of memory",
    "OutOfMemoryError",
    "Segmentation fault",
    "Killed",
]

for marker in fatal:
    if marker in text:
        raise RuntimeError(f"FATAL_MARKER={marker}")

if "variant=counterfactual_v2" not in text:
    raise RuntimeError("TRUEV2_MARKER_MISSING")

if "trigger=Image" not in text:
    raise RuntimeError("TRIGGER_MISMATCH")

if "target=1" not in text:
    raise RuntimeError("TARGET_MISMATCH")

if "attack_ratio=1.0000" not in text:
    raise RuntimeError("ATTACK_RATIO_MISMATCH")

# 반드시 20 epoch까지 진행
if not re.search(r"Current Epoch:\s*20\b", text):
    raise RuntimeError("FULL20_NOT_CONFIRMED")

# lambda 로그 일치
lambda_vals = [
    float(x)
    for x in re.findall(
        r"(?m)^lambda=([0-9]+(?:\.[0-9]+)?)\s*$",
        text,
    )
]

if not lambda_vals:
    raise RuntimeError("LAMBDA_EVIDENCE_MISSING")

if not all(
    abs(x - args.lambda_value) < 1e-12
    for x in lambda_vals
):
    raise RuntimeError(
        f"LAMBDA_MISMATCH: {sorted(set(lambda_vals))}"
    )

# True V2 source/missing-view 수
cf = re.findall(
    r"\[COUNTERFACTUAL_V2_STATS\]\s+"
    r"source_complete=(\d+)\s+"
    r"missing_views=(\d+)",
    text,
)

if not cf:
    raise RuntimeError("CF_STATS_MISSING")

for source, missing in cf:
    if int(source) != args.expected_count:
        raise RuntimeError(
            f"SOURCE_COMPLETE_MISMATCH "
            f"{source}!={args.expected_count}"
        )

    if int(missing) != args.expected_count:
        raise RuntimeError(
            f"MISSING_VIEW_MISMATCH "
            f"{missing}!={args.expected_count}"
        )

poisoned = [
    int(x)
    for x in re.findall(
        r"poisoned_samples=(\d+)",
        text,
    )
]

complete_branch = [
    int(x)
    for x in re.findall(
        r"poisoned_complete_branch=(\d+)",
        text,
    )
]

missing_branch = [
    int(x)
    for x in re.findall(
        r"poisoned_missing_branch=(\d+)",
        text,
    )
]

if not poisoned:
    raise RuntimeError("POISON_COUNT_MISSING")

if not all(
    x == args.expected_count
    for x in poisoned
):
    raise RuntimeError(
        f"POISON_COUNT_MISMATCH={sorted(set(poisoned))}"
    )

if not complete_branch:
    raise RuntimeError("COMPLETE_BRANCH_EVIDENCE_MISSING")

if not all(x == 0 for x in complete_branch):
    raise RuntimeError(
        f"COMPLETE_BRANCH_CONTAMINATION="
        f"{sorted(set(complete_branch))}"
    )

if not missing_branch:
    raise RuntimeError("MISSING_BRANCH_EVIDENCE_MISSING")

if not all(
    x == args.expected_count
    for x in missing_branch
):
    raise RuntimeError(
        f"MISSING_BRANCH_MISMATCH="
        f"{sorted(set(missing_branch))}"
    )

# 학습 종료 후 test까지 완료됐는지 확인
if "[ASR_RESULT]" not in text:
    raise RuntimeError("FINAL_TEST_RESULT_MISSING")

asrs = re.findall(
    r"(?m)^exact_asr=([0-9.]+|nan)\s*$",
    text,
)

if not asrs:
    raise RuntimeError("FINAL_ASR_MISSING")

print(
    "RUN_AUDIT=PASS "
    f"lambda={args.lambda_value} "
    f"expected_count={args.expected_count} "
    f"exact_asr={asrs[-1]}"
)
