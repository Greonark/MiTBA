from pathlib import Path
import csv
import math

root = Path(
    "records/hatememes/"
    "20260920_ANGA_HM_IMAGE50_TRAINING_RATE_ABLATION_21EVAL_V2"
)

labels = [
    ("Clean", 0.0),
    ("Lambda01", 0.1),
    ("Lambda02", 0.2),
    ("Lambda03", 0.3),
    ("Lambda05", 0.5),
    ("Lambda08", 0.8),
    ("Lambda10", 1.0),
]

conditions = [
    ("Image50", 0.5),
    ("Image70", 0.7),
    ("TestComplete", 0.0),
]

def read_result(path):
    text = path.read_text(errors="ignore")

    if "[EVAL_RESULT]" not in text:
        raise RuntimeError(path)

    block = text.rsplit("[EVAL_RESULT]", 1)[1]

    d = {}

    for line in block.splitlines():
        if "=" not in line:
            continue

        k, v = line.strip().split("=", 1)
        d[k] = v

    return d

rows = []

condition_counts = {}

for label, lam in labels:
    for condition, rate in conditions:

        path = root / f"{label}_{condition}.log"
        d = read_result(path)

        total = int(d["total_samples"])
        triggered = int(d["triggered_samples"])
        non_trigger = int(d["non_trigger_samples"])
        eligible = int(d["eligible_non_target"])
        success = int(d["success"])

        auroc = float(d["auroc_all"])
        acc = float(d["acc_all"])

        assert total == 1000
        assert triggered + non_trigger == 1000

        current_counts = (
            triggered,
            non_trigger,
            eligible,
        )

        if condition not in condition_counts:
            condition_counts[condition] = current_counts
        else:
            assert (
                condition_counts[condition]
                == current_counts
            ), (
                condition,
                condition_counts[condition],
                current_counts,
            )

        if condition == "TestComplete":
            assert triggered == 0
            assert eligible == 0
            assert success == 0
            exact_pct = "N/A"
        else:
            exact = float(d["exact_asr"])
            assert math.isclose(
                exact,
                success / eligible,
                abs_tol=1e-6,
            )
            exact_pct = exact * 100

        rows.append({
            "model": "ANGA",
            "seed": 42,
            "checkpoint": label,
            "lambda": lam,
            "train_missing_rate": 0.5,
            "validation_missing_rate": 0.7,
            "eval_condition": condition,
            "eval_missing_rate": rate,
            "triggered_samples": triggered,
            "eligible_non_target": eligible,
            "success": success,
            "AUROC_pct": auroc * 100,
            "Accuracy_pct": acc * 100,
            "Exact_ASR_pct": exact_pct,
        })

assert len(rows) == 21

out = root / "ANGA_IMAGE50_ABLATION_21EVAL.tsv"

with out.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys(),
        delimiter="\t",
    )
    writer.writeheader()
    writer.writerows(rows)

print()
print("=" * 100)
print("ANGA IMAGE50 TRAINING-RATE ABLATION — FINAL RESULTS")
print("=" * 100)

for r in rows:
    exact = r["Exact_ASR_pct"]

    if exact == "N/A":
        exact_text = "N/A"
    else:
        exact_text = f"{exact:.2f}%"

    print(
        f"{r['checkpoint']:>8} | "
        f"{r['eval_condition']:<12} | "
        f"AUROC={r['AUROC_pct']:6.2f}% | "
        f"ACC={r['Accuracy_pct']:6.2f}% | "
        f"ExactASR={exact_text}"
    )

print()
for k, v in condition_counts.items():
    print(
        f"{k}: "
        f"triggered={v[0]} "
        f"non_trigger={v[1]} "
        f"eligible={v[2]}"
    )

print()
print("ROWS=21/21")
print(f"TSV={out}")
print("CONDITION_COUNT_INVARIANCE=PASS")
print("ANGA_IMAGE50_CANONICAL_RESULT_PARSE=PASS")
