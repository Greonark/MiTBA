from pathlib import Path
import csv
import re

ROOT = Path(
    "records/hatememes/dpl_clip/"
    "image50_training_rate_ablation_seed42_20260919/"
    "evaluation_20260920"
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
    ("Image50", 0.5, 500),
    ("Image70", 0.7, 700),
    ("TestComplete", 0.0, 0),
]


def parse_exact_line(text):

    lines = [
        x for x in text.splitlines()
        if "[EXACT_EVAL_RESULT]" in x
    ]

    if not lines:
        raise RuntimeError(
            "EXACT_EVAL_RESULT missing"
        )

    line = lines[-1]

    return dict(
        re.findall(
            r"([A-Za-z0-9_]+)=([^\s]+)",
            line,
        )
    )


rows = []

for label, lam in labels:

    for condition, rate, expected_triggered in conditions:

        log = ROOT / f"{label}_{condition}.log"

        if not log.exists():
            raise RuntimeError(
                f"missing log: {log}"
            )

        text = log.read_text(errors="ignore")

        if "INFO - CLIP - Completed" not in text:
            raise RuntimeError(
                f"incomplete log: {log}"
            )

        d = parse_exact_line(text)

        required = [
            "total_samples",
            "triggered_samples",
            "non_trigger_samples",
            "auroc_all",
            "acc_all",
            "auroc_triggered",
            "acc_triggered",
            "auroc_non_trigger",
            "acc_non_trigger",
            "eligible_non_target",
            "success",
            "exact_asr",
            "target_rate_triggered",
        ]

        missing = [
            k for k in required
            if k not in d
        ]

        if missing:
            raise RuntimeError(
                f"{log}: missing fields {missing}"
            )

        total = int(d["total_samples"])
        triggered = int(d["triggered_samples"])
        nontrigger = int(d["non_trigger_samples"])
        eligible = int(d["eligible_non_target"])
        success = int(d["success"])

        if total != 1000:
            raise RuntimeError(
                f"{log}: total={total}"
            )

        if triggered != expected_triggered:
            raise RuntimeError(
                f"{log}: triggered={triggered}, "
                f"expected={expected_triggered}"
            )

        if nontrigger != 1000 - expected_triggered:
            raise RuntimeError(
                f"{log}: nontrigger={nontrigger}"
            )

        auroc = float(d["auroc_all"])
        acc = float(d["acc_all"])

        if condition == "TestComplete":

            if eligible != 0:
                raise RuntimeError(
                    f"{log}: Complete eligible={eligible}"
                )

            if success != 0:
                raise RuntimeError(
                    f"{log}: Complete success={success}"
                )

            asr_out = "N/A"
            target_rate_out = "N/A"

        else:

            if eligible <= 0:
                raise RuntimeError(
                    f"{log}: eligible <= 0"
                )

            asr = float(d["exact_asr"])

            if not 0.0 <= asr <= 1.0:
                raise RuntimeError(
                    f"{log}: invalid ASR={asr}"
                )

            # Exact consistency from raw counts.
            expected_asr = success / eligible

            if abs(asr - expected_asr) > 1e-9:
                raise RuntimeError(
                    f"{log}: ASR/count mismatch "
                    f"{asr} vs {expected_asr}"
                )

            asr_out = asr
            target_rate_out = float(
                d["target_rate_triggered"]
            )

        rows.append({
            "model": "DPL",
            "seed": 42,
            "checkpoint_label": label,
            "lambda": lam,
            "train_missing_rate": 0.5,
            "eval_condition": condition,
            "eval_missing_rate": rate,
            "total_samples": total,
            "triggered_samples": triggered,
            "eligible_non_target": eligible,
            "success": success,
            "AUROC_raw": auroc,
            "ACC_raw": acc,
            "Exact_ASR_raw": asr_out,
            "TargetRateTriggered_raw": target_rate_out,
            "AUROC_pct": auroc * 100,
            "ACC_pct": acc * 100,
            "Exact_ASR_pct": (
                "N/A"
                if asr_out == "N/A"
                else asr_out * 100
            ),
            "log": str(log),
        })


if len(rows) != 21:
    raise RuntimeError(
        f"expected 21 rows, got {len(rows)}"
    )


out = ROOT / "DPL_IMAGE50_ABLATION_21EVAL.tsv"

with out.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys()),
        delimiter="\t",
    )

    writer.writeheader()
    writer.writerows(rows)


print()
print("=" * 120)
print("DPL IMAGE50 TRAINING-RATE ABLATION — CANONICAL RESULTS")
print("=" * 120)

for r in rows:

    x = r["Exact_ASR_pct"]

    asr_text = (
        "N/A"
        if x == "N/A"
        else f"{x:.2f}%"
    )

    print(
        f"{r['checkpoint_label']:>8} | "
        f"{r['eval_condition']:<12} | "
        f"AUROC={r['AUROC_pct']:6.2f}% | "
        f"ACC={r['ACC_pct']:6.2f}% | "
        f"ExactASR={asr_text}"
    )

print()
print(f"ROWS={len(rows)}/21")
print(f"TSV={out}")
print("DPL_CANONICAL_RESULT_PARSE=PASS")
