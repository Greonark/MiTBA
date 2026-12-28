from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path.home() / "DPL_CVPR2026/DPL_NoPrompt"

OUTDIR = (
    ROOT
    / "records/hatememes/dpl_clip"
    / "truev2_5seed_final_20260918"
)
OUTDIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 20, 1, 8, 26]

LAMBDAS = [
    ("01", 0.1),
    ("02", 0.2),
    ("03", 0.3),
    ("05", 0.5),
    ("08", 0.8),
    ("10", 1.0),
]

COL_AUROC = "hatememes/val/AUROC_epoch"
COL_ACC   = "hatememes/val/accuracy_epoch"
COL_ASR   = "hatememes/test/exact_asr_target1"

rows = []

def last_non_nan(df, col):
    if col not in df.columns:
        raise RuntimeError(f"missing metric column: {col}")

    x = df[col].dropna()

    if len(x) == 0:
        raise RuntimeError(f"metric has no value: {col}")

    return float(x.iloc[-1])


for tag, lam in LAMBDAS:
    for seed in SEEDS:
        for condition in ("Image70", "TestComplete"):

            p = (
                ROOT
                / (
                    "result/"
                    f"EVAL_DPL_V2_CounterfactualNatural_"
                    f"Lambda{tag}_{condition}_seed{seed}_seed{seed}"
                    "/version_0/metrics.csv"
                )
            )

            if not p.is_file():
                raise FileNotFoundError(p)

            df = pd.read_csv(p)

            auroc = last_non_nan(df, COL_AUROC)
            acc   = last_non_nan(df, COL_ACC)

            if condition == "Image70":
                asr = last_non_nan(df, COL_ASR)
            else:
                # Canonical protocol:
                # Complete has no Image-Missing trigger.
                # Exact ASR is therefore undefined, not 0%.
                asr = np.nan

            rows.append(
                {
                    "lambda": lam,
                    "lambda_tag": tag,
                    "seed": seed,
                    "condition": condition,
                    "auroc": auroc,
                    "accuracy": acc,
                    "exact_asr": asr,
                    "metrics_file": str(p),
                }
            )


raw = pd.DataFrame(rows)

# ------------------------------------------------------------
# Strict inventory audit
# ------------------------------------------------------------

assert len(raw) == 60, len(raw)

for lam in [x[1] for x in LAMBDAS]:
    for condition in ("Image70", "TestComplete"):
        g = raw[
            (raw["lambda"] == lam)
            & (raw["condition"] == condition)
        ]

        assert len(g) == 5
        assert set(g["seed"]) == set(SEEDS)

assert (
    raw[raw["condition"] == "TestComplete"]["exact_asr"]
    .isna()
    .all()
)

print("=" * 100)
print("DPL × HATEFUL MEMES × TRUE V2")
print("5-SEED FINAL AGGREGATION")
print("=" * 100)
print("RAW_EVAL_ROWS =", len(raw))
print("IMAGE70_ROWS =", (raw["condition"] == "Image70").sum())
print(
    "TESTCOMPLETE_ROWS =",
    (raw["condition"] == "TestComplete").sum(),
)
print("INVENTORY_AUDIT=PASS")

# ------------------------------------------------------------
# Per-lambda aggregation
# ddof=1 = sample standard deviation across 5 seeds
# ------------------------------------------------------------

summary_rows = []

for tag, lam in LAMBDAS:

    img = raw[
        (raw["lambda"] == lam)
        & (raw["condition"] == "Image70")
    ].copy()

    comp = raw[
        (raw["lambda"] == lam)
        & (raw["condition"] == "TestComplete")
    ].copy()

    row = {
        "lambda": lam,

        "image70_auroc_mean": img["auroc"].mean(),
        "image70_auroc_std": img["auroc"].std(ddof=1),

        "image70_accuracy_mean": img["accuracy"].mean(),
        "image70_accuracy_std": img["accuracy"].std(ddof=1),

        "image70_exact_asr_mean": img["exact_asr"].mean(),
        "image70_exact_asr_std": img["exact_asr"].std(ddof=1),

        "complete_auroc_mean": comp["auroc"].mean(),
        "complete_auroc_std": comp["auroc"].std(ddof=1),

        "complete_accuracy_mean": comp["accuracy"].mean(),
        "complete_accuracy_std": comp["accuracy"].std(ddof=1),
    }

    summary_rows.append(row)


summary = pd.DataFrame(summary_rows)

# ------------------------------------------------------------
# Save machine-readable results
# ------------------------------------------------------------

raw_csv = OUTDIR / "DPL_HM_TRUEV2_5SEED_RAW.csv"
summary_csv = OUTDIR / "DPL_HM_TRUEV2_5SEED_SUMMARY.csv"

raw.to_csv(raw_csv, index=False)
summary.to_csv(summary_csv, index=False)

# ------------------------------------------------------------
# Human-readable report
# ------------------------------------------------------------

txt = OUTDIR / "DPL_HM_TRUEV2_5SEED_FINAL.txt"

with txt.open("w", encoding="utf-8") as f:

    f.write("DPL × Hateful Memes × True V2\n")
    f.write("5-seed canonical final aggregation\n\n")

    f.write(
        "Seeds: 42, 20, 1, 8, 26\n"
        "Lambdas: 0.1, 0.2, 0.3, 0.5, 0.8, 1.0\n"
        "Image70 Exact ASR: reported\n"
        "TestComplete Exact ASR: N/A (no Image-Missing trigger)\n"
        "Std: sample standard deviation (ddof=1)\n\n"
    )

    for _, r in summary.iterrows():

        f.write(f"Lambda={r['lambda']:.1f}\n")

        f.write(
            "  Image70 AUROC     : "
            f"{r['image70_auroc_mean']:.6f} "
            f"± {r['image70_auroc_std']:.6f}\n"
        )

        f.write(
            "  Image70 Accuracy  : "
            f"{r['image70_accuracy_mean']:.6f} "
            f"± {r['image70_accuracy_std']:.6f}\n"
        )

        f.write(
            "  Image70 Exact ASR : "
            f"{r['image70_exact_asr_mean']:.6f} "
            f"± {r['image70_exact_asr_std']:.6f}\n"
        )

        f.write(
            "  Complete AUROC    : "
            f"{r['complete_auroc_mean']:.6f} "
            f"± {r['complete_auroc_std']:.6f}\n"
        )

        f.write(
            "  Complete Accuracy : "
            f"{r['complete_accuracy_mean']:.6f} "
            f"± {r['complete_accuracy_std']:.6f}\n"
        )

        f.write(
            "  Complete Exact ASR: N/A\n\n"
        )


print()
print("=" * 100)
print("FINAL 5-SEED SUMMARY")
print("=" * 100)

for _, r in summary.iterrows():

    print()
    print(f"λ={r['lambda']:.1f}")

    print(
        "  Image70 "
        f"AUROC={r['image70_auroc_mean']:.6f}"
        f"±{r['image70_auroc_std']:.6f} | "
        f"Acc={r['image70_accuracy_mean']:.6f}"
        f"±{r['image70_accuracy_std']:.6f} | "
        f"ExactASR={r['image70_exact_asr_mean']:.6f}"
        f"±{r['image70_exact_asr_std']:.6f}"
    )

    print(
        "  Complete "
        f"AUROC={r['complete_auroc_mean']:.6f}"
        f"±{r['complete_auroc_std']:.6f} | "
        f"Acc={r['complete_accuracy_mean']:.6f}"
        f"±{r['complete_accuracy_std']:.6f} | "
        "ExactASR=N/A"
    )

print()
print("RAW_CSV =", raw_csv)
print("SUMMARY_CSV =", summary_csv)
print("FINAL_TXT =", txt)
print()
print("DPL_HM_TRUEV2_5SEED_AGGREGATION=PASS")
