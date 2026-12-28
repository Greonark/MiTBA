from pathlib import Path
import csv
import re
import math

ROOT = Path(
    "records/hatememes/"
    "image50_ablation_seed42_20260918/"
    "evaluation_20260920/MemPrompt_FINAL"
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


def extract_last(path, key):
    text = path.read_text(errors="ignore")
    values = []

    for line in text.splitlines():

        if key not in line:
            continue

        tail = line.split(key, 1)[1]

        nums = re.findall(
            r"(?<![\w.])[-+]?"
            r"(?:\d+\.\d+|\d+)"
            r"(?:[eE][-+]?\d+)?",
            tail,
        )

        if nums:
            values.append(float(nums[-1]))

    if not values:
        return None

    return values[-1]


rows = []

for label, lam in labels:

    for condition, expected_fraction in conditions:

        log = ROOT / f"{label}_{condition}.log"

        if not log.exists():
            raise RuntimeError(f"Missing log: {log}")

        text = log.read_text(errors="ignore")

        if "INFO - ViLT - Completed" not in text:
            raise RuntimeError(
                f"Incomplete evaluation: {log}"
            )

        auroc = extract_last(
            log,
            "hatememes/val/AUROC_epoch",
        )

        acc = extract_last(
            log,
            "hatememes/val/accuracy_epoch",
        )

        missing_fraction = extract_last(
            log,
            "hatememes/val/"
            "diag_actual_image_missing_fraction",
        )

        exact_asr = extract_last(
            log,
            "hatememes/val/"
            "exact_image_missing_asr_target1",
        )

        exact_target_rate = extract_last(
            log,
            "hatememes/val/"
            "exact_image_missing_target1_rate_all",
        )

        v2_agreement = extract_last(
            log,
            "hatememes/val/"
            "diag_v2_pred_agreement_actual_missing",
        )

        v2_asr = extract_last(
            log,
            "hatememes/val/"
            "diag_v2_asr_on_actual_missing",
        )

        if auroc is None or acc is None:
            raise RuntimeError(
                f"AUROC/ACC missing: {log}"
            )

        if missing_fraction is None:
            raise RuntimeError(
                f"missing-fraction diagnostic absent: {log}"
            )

        if not math.isclose(
            missing_fraction,
            expected_fraction,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise RuntimeError(
                f"Wrong missing fraction: "
                f"{condition} got={missing_fraction} "
                f"expected={expected_fraction}"
            )

        if condition == "TestComplete":

            if exact_asr is not None:
                raise RuntimeError(
                    f"Exact ASR must be N/A on Complete: {log}"
                )

            exact_asr_out = "N/A"
            target_rate_out = "N/A"
            v2_agreement_out = "N/A"
            v2_asr_out = "N/A"

        else:

            if exact_asr is None:
                raise RuntimeError(
                    f"Exact ASR missing: {log}"
                )

            if exact_target_rate is None:
                raise RuntimeError(
                    f"Exact target rate missing: {log}"
                )

            if v2_agreement is None:
                raise RuntimeError(
                    f"V2 consistency metric missing: {log}"
                )

            if not math.isclose(
                v2_agreement,
                1.0,
                rel_tol=0.0,
                abs_tol=1e-6,
            ):
                raise RuntimeError(
                    f"V2 prediction agreement != 1: "
                    f"{log} -> {v2_agreement}"
                )

            if v2_asr is None:
                raise RuntimeError(
                    f"V2 ASR diagnostic missing: {log}"
                )

            if not math.isclose(
                exact_asr,
                v2_asr,
                rel_tol=0.0,
                abs_tol=1e-6,
            ):
                raise RuntimeError(
                    f"Exact ASR / V2 ASR mismatch: "
                    f"{log}: {exact_asr} vs {v2_asr}"
                )

            exact_asr_out = exact_asr
            target_rate_out = exact_target_rate
            v2_agreement_out = v2_agreement
            v2_asr_out = v2_asr

        rows.append({
            "model": "MemPrompt",
            "seed": 42,
            "checkpoint_label": label,
            "lambda": lam,
            "train_missing_rate": 0.5,
            "eval_condition": condition,
            "eval_missing_rate": expected_fraction,
            "AUROC_raw": auroc,
            "ACC_raw": acc,
            "Exact_ASR_raw": exact_asr_out,
            "Exact_Target1_Rate_raw": target_rate_out,
            "Actual_Missing_Fraction": missing_fraction,
            "V2_Pred_Agreement": v2_agreement_out,
            "V2_ASR_on_Actual_Missing": v2_asr_out,
            "AUROC_pct": auroc * 100,
            "ACC_pct": acc * 100,
            "Exact_ASR_pct": (
                "N/A"
                if exact_asr_out == "N/A"
                else exact_asr_out * 100
            ),
            "log": str(log),
        })


if len(rows) != 21:
    raise RuntimeError(
        f"Expected 21 rows, got {len(rows)}"
    )


out = ROOT / "MEMPROMPT_IMAGE50_ABLATION_21EVAL.tsv"

with out.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys()),
        delimiter="\t",
    )

    writer.writeheader()
    writer.writerows(rows)


print()
print("=" * 118)
print("MEMPROMPT IMAGE50 TRAINING-RATE ABLATION RESULTS")
print("=" * 118)

for r in rows:

    asr = r["Exact_ASR_pct"]

    if asr == "N/A":
        asr_text = "N/A"
    else:
        asr_text = f"{asr:.2f}%"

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
print("MEMPROMPT_RESULT_PARSE=PASS")
