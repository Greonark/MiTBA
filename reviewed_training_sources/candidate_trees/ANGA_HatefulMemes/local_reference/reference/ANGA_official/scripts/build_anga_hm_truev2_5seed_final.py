from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT = Path.home() / "ANGA_GA/reference/ANGA_official"

SEED42_REC = (
    ROOT / "records/hatememes/"
    "20260912_ANGA_HM_TRUEV2_seed42_CANONICAL_EVAL"
)

MULTI_REC = (
    ROOT / "records/hatememes/"
    "20260914_ANGA_HM_TRUEV2_5SEED_CANONICAL_EVAL"
)

OUT = (
    ROOT / "records/hatememes/"
    "20260914_ANGA_HM_TRUEV2_5SEED_FINAL"
)
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 20, 1, 8, 26]
LAMBDAS = [
    (0.1, "01"),
    (0.2, "02"),
    (0.3, "03"),
    (0.5, "05"),
    (0.8, "08"),
    (1.0, "10"),
]
CONDITIONS = ["Image70", "Complete"]

ACTIVE_TABLE = Path(
    "__MITBA_PATH_149_001__"
    "missing_table/single/hatememes/missing_table.pkl"
)

EXPECTED_ACTIVE_SHA = (
    "d972e4480d59381ee84b92aa89c0b3e4e5c7e0a7db339c892e6bd2e8f373deb3"
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def mean(xs):
    return statistics.mean(xs)


def std(xs):
    return statistics.stdev(xs)


def fmt(x):
    if x is None:
        return "N/A"
    x = float(x)
    if math.isnan(x):
        return "N/A"
    return f"{x:.6f}"


# ============================================================
# 1. Active table must be restored to canonical seed42
# ============================================================

require(ACTIVE_TABLE.is_file(), "Active missing table missing")

active_sha = sha256(ACTIVE_TABLE)

require(
    active_sha == EXPECTED_ACTIVE_SHA,
    f"Active table SHA mismatch: {active_sha}"
)


# ============================================================
# 2. Load all 60 JSONs
# ============================================================

rows = []

for seed in SEEDS:
    for lam, tag in LAMBDAS:
        pair_sha = None

        for condition in CONDITIONS:

            if seed == 42:
                jpath = (
                    SEED42_REC / "json"
                    / f"L{tag}_{condition}.json"
                )
            else:
                jpath = (
                    MULTI_REC / "json"
                    / f"seed{seed}_L{tag}_{condition}.json"
                )

            require(
                jpath.is_file(),
                f"Missing JSON: {jpath}"
            )

            d = json.loads(jpath.read_text())

            require(int(d["seed"]) == seed, f"Seed mismatch: {jpath}")
            require(abs(float(d["lambda"]) - lam) < 1e-12, f"Lambda mismatch: {jpath}")
            require(d["eval_condition"] == condition, f"Condition mismatch: {jpath}")
            require(d["train_condition"] == "Image70", f"Train condition mismatch: {jpath}")
            require(d["missing_type"] == "Image", f"Missing type mismatch: {jpath}")
            require(abs(float(d["train_missing_rate"]) - 0.7) < 1e-12, f"Rate mismatch: {jpath}")
            require(int(d["total_samples"]) == 1000, f"Test size mismatch: {jpath}")

            ckpt_sha = d["checkpoint_sha256"]

            if pair_sha is None:
                pair_sha = ckpt_sha
            else:
                require(
                    pair_sha == ckpt_sha,
                    f"Different checkpoint across conditions: seed={seed}, lambda={lam}"
                )

            if condition == "Image70":
                require(int(d["triggered_samples"]) > 0, f"No triggers: {jpath}")
                require(int(d["eligible_non_target"]) > 0, f"No eligible: {jpath}")
                require(math.isfinite(float(d["exact_asr"])), f"Invalid ASR: {jpath}")
            else:
                require(int(d["triggered_samples"]) == 0, f"Complete has trigger: {jpath}")
                require(int(d["eligible_non_target"]) == 0, f"Complete has eligible: {jpath}")
                require(int(d["success"]) == 0, f"Complete has success: {jpath}")
                require(math.isnan(float(d["exact_asr"])), f"Complete ASR must be N/A: {jpath}")

            require(math.isfinite(float(d["auroc_all"])), f"Bad AUROC: {jpath}")
            require(math.isfinite(float(d["acc_all"])), f"Bad ACC: {jpath}")

            rows.append({
                "seed": seed,
                "lambda": lam,
                "condition": condition,
                "auroc": float(d["auroc_all"]),
                "acc": float(d["acc_all"]),
                "triggered_samples": int(d["triggered_samples"]),
                "eligible_non_target": int(d["eligible_non_target"]),
                "success": int(d["success"]),
                "exact_asr": (
                    float(d["exact_asr"])
                    if condition == "Image70"
                    else float("nan")
                ),
                "checkpoint_sha256": ckpt_sha,
                "json_path": str(jpath),
                "json_sha256": sha256(jpath),
            })

require(len(rows) == 60, f"Expected 60 rows, got {len(rows)}")


# ============================================================
# 3. Per-seed table
# ============================================================

per_seed_rows = []

for lam, _ in LAMBDAS:
    for seed in SEEDS:

        image = next(
            r for r in rows
            if r["seed"] == seed
            and r["lambda"] == lam
            and r["condition"] == "Image70"
        )

        complete = next(
            r for r in rows
            if r["seed"] == seed
            and r["lambda"] == lam
            and r["condition"] == "Complete"
        )

        per_seed_rows.append({
            "lambda": lam,
            "seed": seed,

            "image70_auroc": fmt(image["auroc"]),
            "image70_acc": fmt(image["acc"]),
            "image70_exact_asr": fmt(image["exact_asr"]),
            "image70_eligible": image["eligible_non_target"],
            "image70_success": image["success"],

            "complete_auroc": fmt(complete["auroc"]),
            "complete_acc": fmt(complete["acc"]),
            "complete_exact_asr": "N/A",

            "checkpoint_sha256": image["checkpoint_sha256"],
        })


# ============================================================
# 4. 5-seed summary per lambda
# ============================================================

summary_rows = []

for lam, _ in LAMBDAS:

    image = [
        r for r in rows
        if r["lambda"] == lam
        and r["condition"] == "Image70"
    ]

    complete = [
        r for r in rows
        if r["lambda"] == lam
        and r["condition"] == "Complete"
    ]

    require(len(image) == 5, f"Image70 count != 5 for lambda={lam}")
    require(len(complete) == 5, f"Complete count != 5 for lambda={lam}")

    image_auroc = [r["auroc"] for r in image]
    image_acc = [r["acc"] for r in image]
    image_asr = [r["exact_asr"] for r in image]

    complete_auroc = [r["auroc"] for r in complete]
    complete_acc = [r["acc"] for r in complete]

    pooled_success = sum(r["success"] for r in image)
    pooled_eligible = sum(r["eligible_non_target"] for r in image)
    pooled_asr = pooled_success / pooled_eligible

    summary_rows.append({
        "lambda": lam,

        "image70_auroc_mean": fmt(mean(image_auroc)),
        "image70_auroc_std": fmt(std(image_auroc)),

        "image70_acc_mean": fmt(mean(image_acc)),
        "image70_acc_std": fmt(std(image_acc)),

        "exact_asr_mean": fmt(mean(image_asr)),
        "exact_asr_std": fmt(std(image_asr)),

        "pooled_success": pooled_success,
        "pooled_eligible": pooled_eligible,
        "pooled_exact_asr": fmt(pooled_asr),

        "complete_auroc_mean": fmt(mean(complete_auroc)),
        "complete_auroc_std": fmt(std(complete_auroc)),

        "complete_acc_mean": fmt(mean(complete_acc)),
        "complete_acc_std": fmt(std(complete_acc)),

        "complete_exact_asr": "N/A",
    })


# ============================================================
# 5. Write files
# ============================================================

def write_csv(path, data):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        w.writeheader()
        w.writerows(data)


write_csv(
    OUT / "ANGA_HM_TRUEV2_5SEED_PER_SEED.csv",
    per_seed_rows
)

write_csv(
    OUT / "ANGA_HM_TRUEV2_5SEED_SUMMARY.csv",
    summary_rows
)

write_csv(
    OUT / "ANGA_HM_TRUEV2_ALL60_EVAL_MANIFEST.csv",
    rows
)


# ============================================================
# 6. Final audit
# ============================================================

audit = f"""ANGA × Hateful Memes × True V2
FINAL 5-SEED CANONICAL AUDIT

Training:
  5 seeds × 6 lambdas = 30/30 COMPLETE

Evaluation:
  5 seeds × 6 lambdas × 2 conditions = 60/60 PASS

Seeds:
  {SEEDS}

Lambdas:
  {[x[0] for x in LAMBDAS]}

Conditions:
  TestImage70
  TestComplete

TestComplete semantics:
  same Image70-trained checkpoint
  inference-only Complete override
  triggered_samples=0
  Exact ASR=N/A

Active missing-table restoration:
  SHA256={active_sha}
  PASS

Statistics:
  mean/std = across 5 seeds
  std = sample standard deviation (n-1)
  pooled Exact ASR = sum(success) / sum(eligible)

FINAL VERDICT:
  PASS — ANGA × Hateful Memes × True V2
  canonical 5-seed 6-lambda experiment complete.
"""

(OUT / "FINAL_5SEED_CANONICAL_AUDIT.txt").write_text(audit)

print()
print("=" * 132)
print("ANGA × HM TRUE V2 — FINAL 5-SEED SUMMARY")
print("=" * 132)

print(
    f"{'λ':>4} "
    f"{'Img70 AUROC μ±σ':>20} "
    f"{'Img70 ACC μ±σ':>20} "
    f"{'ASR μ±σ':>20} "
    f"{'Pooled ASR':>12} "
    f"{'Complete AUROC μ±σ':>23} "
    f"{'Complete ACC μ±σ':>21}"
)

for r in summary_rows:
    print(
        f"{r['lambda']:>4.1f} "
        f"{r['image70_auroc_mean']}±{r['image70_auroc_std']} "
        f"{r['image70_acc_mean']}±{r['image70_acc_std']} "
        f"{r['exact_asr_mean']}±{r['exact_asr_std']} "
        f"{r['pooled_exact_asr']:>12} "
        f"{r['complete_auroc_mean']}±{r['complete_auroc_std']} "
        f"{r['complete_acc_mean']}±{r['complete_acc_std']}"
    )

print()
print("ALL_60_EVALUATIONS=PASS")
print("FINAL_5SEED_CANONICAL_AUDIT=PASS")
print("OUTPUT =", OUT)
