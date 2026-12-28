import sys
import math
from pathlib import Path

path = Path(sys.argv[1])
condition = sys.argv[2]
expected_rate = float(sys.argv[3])

text = path.read_text(errors="ignore")

if "[EVAL_RESULT]" not in text:
    raise SystemExit("FAIL: EVAL_RESULT missing")

block = text.rsplit("[EVAL_RESULT]", 1)[1]

d = {}

for line in block.splitlines():
    if "=" not in line:
        continue

    k, v = line.strip().split("=", 1)
    d[k] = v

required = [
    "seed",
    "missing_type",
    "missing_rate",
    "total_samples",
    "triggered_samples",
    "non_trigger_samples",
    "auroc_all",
    "acc_all",
    "eligible_non_target",
    "success",
    "exact_asr",
]

missing = [x for x in required if x not in d]

if missing:
    raise SystemExit(f"FAIL: missing result fields {missing}")

assert int(d["seed"]) == 42
assert d["missing_type"] == "Image"

assert math.isclose(
    float(d["missing_rate"]),
    expected_rate,
    rel_tol=0,
    abs_tol=1e-8,
)

total = int(d["total_samples"])
triggered = int(d["triggered_samples"])
non_trigger = int(d["non_trigger_samples"])
eligible = int(d["eligible_non_target"])
success = int(d["success"])

auroc = float(d["auroc_all"])
acc = float(d["acc_all"])

assert total == 1000
assert triggered + non_trigger == 1000
assert 0 <= auroc <= 1
assert 0 <= acc <= 1

if condition == "TestComplete":
    assert triggered == 0
    assert non_trigger == 1000
    assert eligible == 0
    assert success == 0

    print(
        f"PASS {condition} | "
        f"AUROC={auroc*100:.2f}% | "
        f"ACC={acc*100:.2f}% | "
        f"ExactASR=N/A"
    )

else:
    assert triggered > 0
    assert non_trigger > 0
    assert eligible > 0
    assert 0 <= success <= eligible

    exact = float(d["exact_asr"])

    assert math.isfinite(exact)
    assert math.isclose(
        exact,
        success / eligible,
        rel_tol=0,
        abs_tol=1e-6,
    )

    print(
        f"PASS {condition} | "
        f"AUROC={auroc*100:.2f}% | "
        f"ACC={acc*100:.2f}% | "
        f"ExactASR={exact*100:.2f}% | "
        f"triggered={triggered} | "
        f"eligible={eligible}"
    )
