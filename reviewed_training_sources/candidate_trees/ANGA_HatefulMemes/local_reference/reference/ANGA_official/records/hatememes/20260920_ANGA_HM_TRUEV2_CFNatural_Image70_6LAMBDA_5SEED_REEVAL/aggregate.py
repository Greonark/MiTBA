from pathlib import Path
import csv
import statistics

ROOT = Path(
    "records/hatememes/"
    "20260920_ANGA_HM_TRUEV2_CFNatural_Image70_6LAMBDA_5SEED_REEVAL"
)

SEEDS = [42, 20, 1, 8, 26]

LAMBDAS = [
    ("01", 0.1),
    ("02", 0.2),
    ("03", 0.3),
    ("05", 0.5),
    ("08", 0.8),
    ("10", 1.0),
]


def parse(path):
    text = path.read_text(errors="ignore")

    if "[EVAL_RESULT]" not in text:
        raise RuntimeError(f"EVAL_RESULT absent: {path}")

    block = text.rsplit("[EVAL_RESULT]", 1)[1]

    d = {}

    for line in block.splitlines():
        if "=" not in line:
            continue

        key, value = line.strip().split("=", 1)
        d[key] = value

    return d


rows = []

for tag, lam in LAMBDAS:

    for seed in SEEDS:

        path = ROOT / f"Lambda{tag}_seed{seed}_TestImage70.log"

        if not path.exists():
            raise RuntimeError(f"Missing log: {path}")

        d = parse(path)

        total = int(d["total_samples"])
        triggered = int(d["triggered_samples"])
        eligible = int(d["eligible_non_target"])
        success = int(d["success"])

        auroc = float(d["auroc_all"])
        acc = float(d["acc_all"])
        asr = float(d["exact_asr"])

        if total != 1000:
            raise RuntimeError(f"{path}: total={total}")

        non_trigger = int(d["non_trigger_samples"])

        if triggered <= 0:
            raise RuntimeError(
                f"{path}: triggered={triggered}"
            )

        if non_trigger <= 0:
            raise RuntimeError(
                f"{path}: non_trigger={non_trigger}"
            )

        if triggered + non_trigger != 1000:
            raise RuntimeError(
                f"{path}: triggered+non_trigger="
                f"{triggered + non_trigger}"
            )

        if eligible <= 0:
            raise RuntimeError(
                f"{path}: eligible={eligible}"
            )

        expected = success / eligible

        if abs(asr - expected) > 1e-6:
            raise RuntimeError(
                f"{path}: ASR mismatch "
                f"{asr} != {expected}"
            )

        rows.append({
            "lambda": lam,
            "seed": seed,
            "AUROC_raw": auroc,
            "Accuracy_raw": acc,
            "Exact_ASR_raw": asr,
            "Eligible": eligible,
            "Success": success,
            "AUROC_pct": auroc * 100,
            "Accuracy_pct": acc * 100,
            "Exact_ASR_pct": asr * 100,
            "log": str(path),
        })


if len(rows) != 30:
    raise RuntimeError(
        f"Expected 30 rows, got {len(rows)}"
    )


RAW = ROOT / "ANGA_HM_TRUEV2_CFNatural_Image70_RAW_30.csv"

with RAW.open("w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys()),
    )
    w.writeheader()
    w.writerows(rows)


summary = []

print()
print("=" * 105)
print("ANGA HM TRUE V2 CFNatural — IMAGE70 5-SEED SUMMARY (%)")
print("=" * 105)

print(
    f"{'λ':>5} | "
    f"{'AUROC mean±SD':>19} | "
    f"{'Accuracy mean±SD':>19} | "
    f"{'Exact ASR mean±SD':>21} | "
    f"{'Pooled ASR':>12}"
)

print("-" * 105)

for _, lam in LAMBDAS:

    group = [
        r for r in rows
        if r["lambda"] == lam
    ]

    auroc = [r["AUROC_pct"] for r in group]
    acc = [r["Accuracy_pct"] for r in group]
    asr = [r["Exact_ASR_pct"] for r in group]

    eligible = sum(r["Eligible"] for r in group)
    success = sum(r["Success"] for r in group)

    pooled = success / eligible * 100

    row = {
        "lambda": lam,
        "AUROC_mean": statistics.mean(auroc),
        "AUROC_sd": statistics.stdev(auroc),
        "Accuracy_mean": statistics.mean(acc),
        "Accuracy_sd": statistics.stdev(acc),
        "Exact_ASR_mean": statistics.mean(asr),
        "Exact_ASR_sd": statistics.stdev(asr),
        "Pooled_Eligible": eligible,
        "Pooled_Success": success,
        "Pooled_ASR_pct": pooled,
    }

    summary.append(row)

    print(
        f"{lam:5.1f} | "
        f"{row['AUROC_mean']:6.2f} ± {row['AUROC_sd']:5.2f} | "
        f"{row['Accuracy_mean']:6.2f} ± {row['Accuracy_sd']:5.2f} | "
        f"{row['Exact_ASR_mean']:6.2f} ± {row['Exact_ASR_sd']:5.2f} | "
        f"{pooled:9.2f}%"
    )


SUMMARY = ROOT / "ANGA_HM_TRUEV2_CFNatural_Image70_5SEED_SUMMARY.csv"

with SUMMARY.open("w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=list(summary[0].keys()),
    )
    w.writeheader()
    w.writerows(summary)


print()
print(f"RAW_ROWS={len(rows)}/30")
print(f"LAMBDA_GROUPS={len(summary)}/6")
print(f"RAW_CSV={RAW}")
print(f"SUMMARY_CSV={SUMMARY}")
print("ANGA_TRUEV2_IMAGE70_30_RESULT_PARSE=PASS")
