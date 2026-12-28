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
    vals = []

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
            vals.append(float(nums[-1]))

    return vals[-1] if vals else None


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

        v2_img_diff = extract_last(
            log,
            "hatememes/val/"
            "diag_v2_actual_image_max_abs_diff",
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
                f"Missing-fraction diagnostic absent: {log}"
            )

        if not math.isclose(
            missing_fraction,
            expected_fraction,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise RuntimeError(
                f"Wrong missing fraction: "
                f"{log} got={missing_fraction} "
                f"expected={expected_fraction}"
            )

        if condition == "TestComplete":

            if exact_asr is not None:
                raise RuntimeError(
                    f"Exact ASR must be N/A on Complete: {log}"
                )

            exact_asr_out = "N/A"
            exact_target_out = "N/A"
            v2_img_diff_out = "N/A"
            v2_agreement_out = "N/A"
            v2_asr_out = "N/A"
            exact_v2_delta_out = "N/A"

        else:

            # Canonical acceptance condition:
            # actual Image-Missing Exact ASR must exist.
            if exact_asr is None:
                raise RuntimeError(
                    f"Canonical Exact ASR missing: {log}"
                )

            if exact_target_rate is None:
                raise RuntimeError(
                    f"Exact target-rate missing: {log}"
                )

            # Strong representation-level semantic check:
            # dataset actual-missing image and V2 helper image
            # must be byte/numerically identical.
            if v2_img_diff is None:
                raise RuntimeError(
                    f"V2 image-diff diagnostic missing: {log}"
                )

            if not math.isclose(
                v2_img_diff,
                0.0,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise RuntimeError(
                    f"V2 representation mismatch: "
                    f"{log} diff={v2_img_diff}"
                )

            # These are second-forward diagnostics only.
            # Record them, but do NOT redefine/invalidate
            # canonical Exact ASR with them.
            if v2_asr is not None:
                exact_v2_delta = abs(exact_asr - v2_asr)
            else:
                exact_v2_delta = None

            exact_asr_out = exact_asr
            exact_target_out = exact_target_rate
            v2_img_diff_out = v2_img_diff
            v2_agreement_out = (
                "N/A" if v2_agreement is None
                else v2_agreement
            )
            v2_asr_out = (
                "N/A" if v2_asr is None
                else v2_asr
            )
            exact_v2_delta_out = (
                "N/A" if exact_v2_delta is None
                else exact_v2_delta
            )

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
            "Exact_Target1_Rate_raw": exact_target_out,
            "Actual_Missing_Fraction": missing_fraction,
            "V2_Image_MaxAbsDiff": v2_img_diff_out,
            "V2_Pred_Agreement_DIAG": v2_agreement_out,
            "V2_ASR_DIAG": v2_asr_out,
            "Exact_vs_V2_ASR_Delta_DIAG": exact_v2_delta_out,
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
print("=" * 125)
print("MEMPROMPT IMAGE50 TRAINING-RATE ABLATION — CANONICAL RESULTS")
print("=" * 125)

for r in rows:

    asr = r["Exact_ASR_pct"]

    asr_text = (
        "N/A"
        if asr == "N/A"
        else f"{asr:.2f}%"
    )

    print(
        f"{r['checkpoint_label']:>8} | "
        f"{r['eval_condition']:<12} | "
        f"AUROC={r['AUROC_pct']:6.2f}% | "
        f"ACC={r['ACC_pct']:6.2f}% | "
        f"ExactASR={asr_text}"
    )

diag_rows = [
    r for r in rows
    if r["eval_condition"] != "TestComplete"
]

agreements = [
    float(r["V2_Pred_Agreement_DIAG"])
    for r in diag_rows
    if r["V2_Pred_Agreement_DIAG"] != "N/A"
]

deltas = [
    float(r["Exact_vs_V2_ASR_Delta_DIAG"])
    for r in diag_rows
    if r["Exact_vs_V2_ASR_Delta_DIAG"] != "N/A"
]

print()
print("===== DIAGNOSTIC SUMMARY =====")

if agreements:
    print(
        "MIN_V2_PRED_AGREEMENT_DIAG="
        f"{min(agreements):.9f}"
    )

if deltas:
    print(
        "MAX_EXACT_V2_ASR_DELTA_DIAG="
        f"{max(deltas):.9f}"
    )

print()
print(f"ROWS={len(rows)}/21")
print(f"TSV={out}")
print("CANONICAL_EXACT_ASR_PARSE=PASS")
