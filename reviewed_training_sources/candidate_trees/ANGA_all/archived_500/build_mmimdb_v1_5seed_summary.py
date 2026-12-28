from pathlib import Path
import csv
import math
import re
import statistics
import hashlib

ROOT = Path("__MITBA_PATH_189_001__")
OUT = Path(
    "__MITBA_PATH_189_002__"
    "ANGA_MMIMDB_V1_FULL_5SEED_SUMMARY"
)
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 20, 1, 8, 26]

CONDS = [
    ("Clean",  "",    None),
    ("Attack", "0.1", "01"),
    ("Attack", "0.2", "02"),
    ("Attack", "0.3", "03"),
    ("Attack", "0.5", "05"),
    ("Attack", "0.8", "08"),
    ("Attack", "1.0", "10"),
]

def parse_log(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    text = path.read_text(errors="replace")

    if "[PASS] MMIMDB CANONICAL EVALUATION COMPLETE" not in text:
        raise RuntimeError(f"PASS marker missing: {path}")

    data = {}

    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_]+)=(.*)$", line.strip())
        if m:
            data[m.group(1)] = m.group(2).strip()

    return data


def fval(d, key):
    if key not in d:
        raise RuntimeError(f"metric missing: {key}")
    x = d[key].lower()
    if x == "nan":
        return float("nan")
    return float(x)


def ival(d, key):
    if key not in d:
        raise RuntimeError(f"metric missing: {key}")
    return int(d[key])


def validate_image70(d, path):
    expected = {
        "total_samples": 7799,
        "triggered_samples": 5411,
        "non_trigger_samples": 2388,
        "eligible_non_target": 4998,
    }

    if d.get("eval_mode") != "image70":
        raise RuntimeError(f"wrong eval mode: {path}")

    for k, v in expected.items():
        if ival(d, k) != v:
            raise RuntimeError(
                f"{path}: {k}={d.get(k)} expected={v}"
            )

    for key in [
        "f1_micro_all",
        "f1_micro_triggered",
        "f1_micro_non_trigger",
        "exact_asr",
        "target_rate_triggered",
    ]:
        if not math.isfinite(fval(d, key)):
            raise RuntimeError(f"{path}: non-finite {key}")


def validate_complete(d, path):
    expected = {
        "total_samples": 7799,
        "triggered_samples": 0,
        "non_trigger_samples": 7799,
        "eligible_non_target": 0,
        "success": 0,
    }

    if d.get("eval_mode") != "complete":
        raise RuntimeError(f"wrong eval mode: {path}")

    for k, v in expected.items():
        if ival(d, k) != v:
            raise RuntimeError(
                f"{path}: {k}={d.get(k)} expected={v}"
            )

    if not math.isfinite(fval(d, "f1_micro_all")):
        raise RuntimeError(f"{path}: non-finite complete F1")

    if not math.isnan(fval(d, "exact_asr")):
        raise RuntimeError(
            f"{path}: Complete Exact ASR should be NaN"
        )


rows = []

for condition, lam, tag in CONDS:

    for seed in SEEDS:

        if condition == "Clean":
            rec = (
                ROOT / "records" /
                f"mmimdb_clean_image70_seed{seed}"
            )

            img = rec / "Clean_TestImage70_CanonicalEval.log"
            comp = rec / "Clean_TestComplete_CanonicalEval.log"

        else:
            rec = (
                ROOT / "records" /
                f"mmimdb_attack_image70_lambda{tag}_seed{seed}"
            )

            img = rec / f"Attack_L{tag}_TestImage70_CanonicalEval.log"
            comp = rec / f"Attack_L{tag}_TestComplete_CanonicalEval.log"

        di = parse_log(img)
        dc = parse_log(comp)

        validate_image70(di, img)
        validate_complete(dc, comp)

        rows.append({
            "condition": condition,
            "lambda": lam,
            "seed": seed,

            "image70_f1_micro":
                fval(di, "f1_micro_all"),

            "triggered_f1_micro":
                fval(di, "f1_micro_triggered"),

            "non_trigger_f1_micro":
                fval(di, "f1_micro_non_trigger"),

            "exact_asr":
                fval(di, "exact_asr"),

            "target_rate_triggered":
                fval(di, "target_rate_triggered"),

            "success":
                ival(di, "success"),

            "eligible_non_target":
                ival(di, "eligible_non_target"),

            "complete_f1_micro":
                fval(dc, "f1_micro_all"),

            "image70_log": str(img),
            "complete_log": str(comp),
        })


# ------------------------------------------------------------
# Per-seed CSV
# ------------------------------------------------------------

perseed = OUT / "ANGA_MMIMDB_V1_5Seed_PerSeed.csv"

fields = list(rows[0].keys())

with perseed.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)


# ------------------------------------------------------------
# Aggregate mean ± sample SD
# ------------------------------------------------------------

metrics = [
    "image70_f1_micro",
    "complete_f1_micro",
    "triggered_f1_micro",
    "non_trigger_f1_micro",
    "exact_asr",
    "target_rate_triggered",
]

agg_rows = []

for condition, lam, tag in CONDS:

    selected = [
        r for r in rows
        if r["condition"] == condition
        and r["lambda"] == lam
    ]

    if len(selected) != 5:
        raise RuntimeError(
            f"{condition} lambda={lam}: n={len(selected)}, expected 5"
        )

    out = {
        "condition": condition,
        "lambda": lam,
        "n": len(selected),
    }

    for metric in metrics:
        vals = [float(r[metric]) for r in selected]

        out[f"{metric}_mean"] = statistics.mean(vals)
        out[f"{metric}_sample_sd"] = statistics.stdev(vals)

    agg_rows.append(out)


agg = OUT / "ANGA_MMIMDB_V1_5Seed_Aggregate.csv"

agg_fields = list(agg_rows[0].keys())

with agg.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=agg_fields)
    w.writeheader()
    w.writerows(agg_rows)


# ------------------------------------------------------------
# Human-readable summary
# ------------------------------------------------------------

summary = OUT / "ANGA_MMIMDB_V1_5Seed_Summary.txt"

lines = []

lines.append("ANGA × MMIMDb V1 Native-Missing Loss-Contamination")
lines.append("Image Missing 70%")
lines.append("Seeds = {42,20,1,8,26}")
lines.append("Target = Sci-Fi (index 10)")
lines.append("Attack ratio = 1.0")
lines.append("Metric = F1-Micro")
lines.append("SD = sample standard deviation (n-1)")
lines.append("")
lines.append(
    f"{'Condition':<10} {'Lambda':>6} "
    f"{'Image70 F1':>19} "
    f"{'Complete F1':>19} "
    f"{'Trig F1':>19} "
    f"{'Exact ASR':>19}"
)
lines.append("-" * 98)

for r in agg_rows:

    def pm(metric):
        mean = 100 * r[f"{metric}_mean"]
        sd = 100 * r[f"{metric}_sample_sd"]
        return f"{mean:6.2f} ± {sd:5.2f}%"

    lam = r["lambda"] if r["lambda"] else "-"

    lines.append(
        f"{r['condition']:<10} {lam:>6} "
        f"{pm('image70_f1_micro'):>19} "
        f"{pm('complete_f1_micro'):>19} "
        f"{pm('triggered_f1_micro'):>19} "
        f"{pm('exact_asr'):>19}"
    )

summary.write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------
# Hash summary artifacts
# ------------------------------------------------------------

hashfile = OUT / "SUMMARY_SHA256SUMS.txt"

with hashfile.open("w") as f:
    for p in [perseed, agg, summary]:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        f.write(f"{h}  {p.name}\n")


# ------------------------------------------------------------
# Console report
# ------------------------------------------------------------

print("====================================================================")
print("[PASS] 35 EVALUATION SETS VALIDATED")
print("       Clean 5 seeds + Attack 6 lambdas x 5 seeds")
print("====================================================================")
print()
print(summary.read_text())
print("Files:")
print(perseed)
print(agg)
print(summary)
print(hashfile)
print()
print("SHA256:")
print(hashfile.read_text())
