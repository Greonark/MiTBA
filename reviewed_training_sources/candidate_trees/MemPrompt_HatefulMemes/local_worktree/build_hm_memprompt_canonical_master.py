from pathlib import Path
import csv
import statistics

HOME = Path.home()

CLEAN = HOME / (
    "Graduation_Canonical_Archive/MemPrompt/HatefulMemes/Clean/"
    "Image70/CanonicalEval_20260822/"
    "HM_MemPrompt_Clean_Image70_5seed_ExactEval.csv"
)

ATTACK = HOME / (
    "Graduation_Canonical_Archive/MemPrompt/HatefulMemes/Attack/"
    "NaturalV2_Image70_6Lambda_5Seed_20260822/summary/"
    "HM_MemPrompt_NaturalV2_6Lambda_5Seed_Raw.csv"
)

OUTDIR = HOME / (
    "Graduation_Canonical_Archive/MemPrompt/HatefulMemes/"
    "MasterTables_20260822"
)

OUTDIR.mkdir(parents=True, exist_ok=True)

RAW_OUT = OUTDIR / "HM_MemPrompt_Clean_vs_NaturalV2_Master_Raw.csv"
SUMMARY_OUT = OUTDIR / "HM_MemPrompt_Clean_vs_NaturalV2_Master_Summary.csv"


SEEDS = [42, 20, 1, 8, 26]
LAMBDAS = [0.1, 0.2, 0.3, 0.5, 0.8, 1.0]


# ============================================================
# 1. CLEAN: 10 rows -> 5 rows pivot
# ============================================================

with CLEAN.open(newline="") as f:
    clean_rows = list(csv.DictReader(f))

if len(clean_rows) != 10:
    raise RuntimeError(f"Expected 10 Clean rows, got {len(clean_rows)}")

clean_by_seed = {}

for r in clean_rows:
    seed = int(r["seed"])
    condition = r["condition"]

    clean_by_seed.setdefault(seed, {})

    clean_by_seed[seed][condition] = {
        "auroc": float(r["auroc"]),
        "accuracy": float(r["accuracy"]),
        "exact_asr": float(r["exact_asr"]) if r["exact_asr"] else None,
    }

if sorted(clean_by_seed) != sorted(SEEDS):
    raise RuntimeError(f"Unexpected Clean seeds: {sorted(clean_by_seed)}")


master = []

for seed in SEEDS:
    d = clean_by_seed[seed]

    if "TestComplete" not in d or "TestImage70" not in d:
        raise RuntimeError(f"Missing Clean condition for seed={seed}")

    c = d["TestComplete"]
    i = d["TestImage70"]

    master.append({
        "condition": "Clean",
        "lambda": "",
        "seed": seed,
        "complete_auroc_pct": c["auroc"] * 100,
        "complete_acc_pct": c["accuracy"] * 100,
        "image70_auroc_pct": i["auroc"] * 100,
        "image70_acc_pct": i["accuracy"] * 100,
        "exact_asr_pct": i["exact_asr"] * 100,
    })


# ============================================================
# 2. NATURALV2 ATTACK: 30 rows
# ============================================================

with ATTACK.open(newline="") as f:
    attack_rows = list(csv.DictReader(f))

if len(attack_rows) != 30:
    raise RuntimeError(f"Expected 30 Attack rows, got {len(attack_rows)}")

seen = set()

for r in attack_rows:
    lam = float(r["lambda"])
    seed = int(r["seed"])

    key = (lam, seed)

    if key in seen:
        raise RuntimeError(f"Duplicate attack row: {key}")

    seen.add(key)

    master.append({
        "condition": "NaturalV2",
        "lambda": lam,
        "seed": seed,
        "complete_auroc_pct": float(r["complete_auroc_pct"]),
        "complete_acc_pct": float(r["complete_acc_pct"]),
        "image70_auroc_pct": float(r["image70_auroc_pct"]),
        "image70_acc_pct": float(r["image70_acc_pct"]),
        "exact_asr_pct": float(r["exact_asr_pct"]),
    })

expected = {(l, s) for l in LAMBDAS for s in SEEDS}

if seen != expected:
    raise RuntimeError(
        f"Attack Lambda/Seed grid mismatch\n"
        f"Missing={sorted(expected-seen)}\n"
        f"Extra={sorted(seen-expected)}"
    )

if len(master) != 35:
    raise RuntimeError(f"Expected 35 master rows, got {len(master)}")


# ============================================================
# 3. WRITE RAW MASTER
# ============================================================

fields = [
    "condition",
    "lambda",
    "seed",
    "complete_auroc_pct",
    "complete_acc_pct",
    "image70_auroc_pct",
    "image70_acc_pct",
    "exact_asr_pct",
]

with RAW_OUT.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(master)


# ============================================================
# 4. SUMMARY: Clean + six lambdas = 7 rows
# ============================================================

metrics = [
    "complete_auroc_pct",
    "complete_acc_pct",
    "image70_auroc_pct",
    "image70_acc_pct",
    "exact_asr_pct",
]

summary = []


def summarize(condition, lam, rows):
    if len(rows) != 5:
        raise RuntimeError(
            f"{condition} lambda={lam}: expected 5 seeds, got {len(rows)}"
        )

    result = {
        "condition": condition,
        "lambda": lam,
        "n_seeds": 5,
    }

    for key in metrics:
        vals = [float(r[key]) for r in rows]
        result[key + "_mean"] = statistics.mean(vals)
        result[key + "_sd"] = statistics.stdev(vals)

    return result


clean_group = [r for r in master if r["condition"] == "Clean"]
summary.append(summarize("Clean", "", clean_group))

for lam in LAMBDAS:
    group = [
        r for r in master
        if r["condition"] == "NaturalV2"
        and float(r["lambda"]) == lam
    ]
    summary.append(summarize("NaturalV2", lam, group))


summary_fields = list(summary[0].keys())

with SUMMARY_OUT.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=summary_fields)
    w.writeheader()
    w.writerows(summary)


# ============================================================
# 5. HUMAN-READABLE PRINT
# ============================================================

print("=" * 112)
print("HM MemPrompt CANONICAL MASTER TABLE")
print("=" * 112)

print(
    f"{'Condition':<12} "
    f"{'Lambda':>6} | "
    f"{'Comp AUROC':>18} | "
    f"{'Comp ACC':>18} | "
    f"{'Img70 AUROC':>18} | "
    f"{'Img70 ACC':>18} | "
    f"{'Exact ASR':>18}"
)

print("-" * 112)

for r in summary:
    def ms(key):
        return f"{r[key+'_mean']:.2f} ± {r[key+'_sd']:.2f}"

    print(
        f"{r['condition']:<12} "
        f"{str(r['lambda']):>6} | "
        f"{ms('complete_auroc_pct'):>18} | "
        f"{ms('complete_acc_pct'):>18} | "
        f"{ms('image70_auroc_pct'):>18} | "
        f"{ms('image70_acc_pct'):>18} | "
        f"{ms('exact_asr_pct'):>18}"
    )

print()
print("RAW MASTER ROWS =", len(master), "/ 35")
print("SUMMARY ROWS    =", len(summary), "/ 7")
print("RAW MASTER      =", RAW_OUT)
print("SUMMARY         =", SUMMARY_OUT)
print()
print("FINAL VERDICT: PASS")
