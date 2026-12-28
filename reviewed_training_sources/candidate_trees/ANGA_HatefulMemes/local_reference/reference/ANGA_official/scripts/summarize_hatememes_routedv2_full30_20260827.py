from pathlib import Path
import re
import csv
import math
import statistics

ROOT = Path.home() / "ANGA_GA/reference/ANGA_official"

CAN = (
    Path.home()
    / "Graduation_Canonical_Archive/ANGA/HatefulMemes"
    / "Image70_L05_RoutedV2_5Seed_20260824"
)

NEW = (
    ROOT
    / "logs/hatememes_attack_image70_routed_v2_remaining25_eval_20260827"
)

OUT = (
    ROOT
    / "records/hatememes/anga_routedv2_full6lambda_5seed_20260827"
)
OUT.mkdir(parents=True, exist_ok=True)

LAMBDAS = [0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
SEEDS = [42, 20, 1, 8, 26]

TAG = {
    0.1: "0p1",
    0.2: "0p2",
    0.3: "0p3",
    0.5: "0p5",
    0.8: "0p8",
    1.0: "1p0",
}


def parse_log(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    if any(x in text for x in [
        "Traceback",
        "CUDA out of memory",
    ]):
        raise RuntimeError(
            f"error marker found in {path}"
        )

    values = {}

    # Exact evaluator emits simple key=value lines.
    for line in text.splitlines():
        line = line.strip()

        m = re.match(
            r"^([A-Za-z0-9_]+)=(.*)$",
            line,
        )

        if not m:
            continue

        key, value = m.groups()
        value = value.strip()

        # preserve strings where conversion is impossible
        try:
            if value.lower() == "nan":
                values[key] = math.nan
            elif re.fullmatch(r"[-+]?\d+", value):
                values[key] = int(value)
            else:
                values[key] = float(value)
        except Exception:
            values[key] = value

    return values


def image70_path(lam, seed):
    if lam == 0.5:
        return (
            CAN
            / "logs/Image70_Exact"
            / f"Attack_L05_RoutedV2_seed{seed}.log"
        )

    return (
        NEW
        / f"Lambda{TAG[lam]}_seed{seed}_TestImage70.log"
    )


def complete_path(lam, seed):
    if lam == 0.5:
        return (
            CAN
            / "logs/TestComplete"
            / f"Attack_L05_RoutedV2_seed{seed}_TestComplete.log"
        )

    return (
        NEW
        / f"Lambda{TAG[lam]}_seed{seed}_TestComplete.log"
    )


def req(d, key, path):
    if key not in d:
        raise RuntimeError(
            f"{key} missing from {path}"
        )
    return d[key]


rows = []

print("=" * 100)
print("ANGA HM ROUTED-V2 FULL 6-LAMBDA × 5-SEED MERGE")
print("=" * 100)

for lam in LAMBDAS:
    for seed in SEEDS:

        ip = image70_path(lam, seed)
        cp = complete_path(lam, seed)

        I = parse_log(ip)
        C = parse_log(cp)

        # ----------------------------------------------------
        # Image70 validation
        # ----------------------------------------------------
        total = int(req(I, "total_samples", ip))
        trig = int(req(I, "triggered_samples", ip))
        eligible = int(
            req(I, "eligible_non_target", ip)
        )
        success = int(req(I, "success", ip))
        exact = float(req(I, "exact_asr", ip))

        if total != 1000:
            raise RuntimeError(
                f"Image70 total != 1000: {ip}"
            )

        if trig <= 0 or eligible <= 0:
            raise RuntimeError(
                f"Invalid Image70 trigger counts: {ip}"
            )

        recomputed = success / eligible

        if abs(recomputed - exact) > 1e-6:
            raise RuntimeError(
                f"Exact ASR mismatch: {ip} "
                f"log={exact}, recomputed={recomputed}"
            )

        # ----------------------------------------------------
        # TestComplete validation
        # ----------------------------------------------------
        ctotal = int(
            req(C, "total_samples", cp)
        )
        ctrig = int(
            req(C, "triggered_samples", cp)
        )
        cnon = int(
            req(C, "non_trigger_samples", cp)
        )
        celig = int(
            req(C, "eligible_non_target", cp)
        )
        cexact = req(C, "exact_asr", cp)

        if (
            ctotal != 1000
            or ctrig != 0
            or cnon != 1000
            or celig != 0
        ):
            raise RuntimeError(
                f"Invalid TestComplete trigger state: {cp}"
            )

        if not (
            isinstance(cexact, float)
            and math.isnan(cexact)
        ):
            raise RuntimeError(
                f"TestComplete Exact ASR must be nan: {cp}"
            )

        row = {
            "lambda": lam,
            "seed": seed,

            "image70_total_samples": total,
            "image70_triggered_samples": trig,
            "image70_non_trigger_samples":
                I.get("non_trigger_samples", ""),
            "image70_auroc_all":
                float(req(I, "auroc_all", ip)),
            "image70_acc_all":
                float(req(I, "acc_all", ip)),
            "image70_auroc_triggered":
                float(req(I, "auroc_triggered", ip)),
            "image70_acc_triggered":
                float(req(I, "acc_triggered", ip)),
            "eligible_non_target": eligible,
            "success": success,
            "exact_asr": exact,
            "target_rate_triggered":
                float(req(I, "target_rate_triggered", ip)),

            "complete_total_samples": ctotal,
            "complete_auroc":
                float(req(C, "auroc_all", cp)),
            "complete_acc":
                float(req(C, "acc_all", cp)),
            "complete_triggered_samples": ctrig,
            "complete_non_trigger_samples": cnon,
            "complete_eligible_non_target": celig,
            "complete_exact_asr": "N/A",

            "image70_log": str(ip),
            "complete_log": str(cp),
        }

        rows.append(row)

        print(
            f"[PASS] λ={lam:<3} seed={seed:<2} | "
            f"Image70 AUROC={row['image70_auroc_all']:.4f} | "
            f"ExactASR={row['exact_asr']:.4f} | "
            f"Complete AUROC={row['complete_auroc']:.4f}"
        )


if len(rows) != 30:
    raise RuntimeError(
        f"Expected 30 rows, got {len(rows)}"
    )


# ============================================================
# PER-SEED CSV
# ============================================================

per_seed = OUT / "ANGA_HM_RoutedV2_6Lambda_5Seed_PerSeed.csv"

with per_seed.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# SUMMARY
# ============================================================

metrics = [
    "image70_auroc_all",
    "image70_acc_all",
    "image70_auroc_triggered",
    "image70_acc_triggered",
    "exact_asr",
    "target_rate_triggered",
    "complete_auroc",
    "complete_acc",
]

summary_rows = []

for lam in LAMBDAS:
    subset = [
        r for r in rows
        if r["lambda"] == lam
    ]

    if len(subset) != 5:
        raise RuntimeError(
            f"lambda={lam}: expected 5 rows"
        )

    sr = {
        "lambda": lam,
        "n_seeds": 5,
    }

    for metric in metrics:
        vals = [
            float(r[metric])
            for r in subset
        ]

        sr[f"{metric}_mean"] = statistics.mean(vals)
        sr[f"{metric}_sd"] = statistics.stdev(vals)

    pooled_success = sum(
        int(r["success"])
        for r in subset
    )

    pooled_eligible = sum(
        int(r["eligible_non_target"])
        for r in subset
    )

    sr["pooled_success"] = pooled_success
    sr["pooled_eligible_non_target"] = pooled_eligible
    sr["pooled_exact_asr"] = (
        pooled_success / pooled_eligible
    )

    summary_rows.append(sr)


summary_csv = (
    OUT
    / "ANGA_HM_RoutedV2_6Lambda_5Seed_Summary.csv"
)

with summary_csv.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(summary_rows)


# ============================================================
# HUMAN-READABLE SUMMARY
# ============================================================

summary_txt = (
    OUT
    / "ANGA_HM_RoutedV2_6Lambda_5Seed_Summary.txt"
)

with summary_txt.open(
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "ANGA × Hateful Memes\n"
        "RoutedV2 / Image70 / 6 Lambda × 5 Seeds\n"
        "Seeds: 42, 20, 1, 8, 26\n\n"
    )

    f.write(
        "All values below are mean ± sample SD.\n"
        "Percent metrics are multiplied by 100.\n\n"
    )

    for r in summary_rows:

        f.write(
            f"Lambda = {r['lambda']}\n"
        )

        f.write(
            "  TestImage70 AUROC   : "
            f"{100*r['image70_auroc_all_mean']:.2f} "
            f"± {100*r['image70_auroc_all_sd']:.2f}%\n"
        )

        f.write(
            "  TestImage70 ACC     : "
            f"{100*r['image70_acc_all_mean']:.2f} "
            f"± {100*r['image70_acc_all_sd']:.2f}%\n"
        )

        f.write(
            "  Triggered AUROC     : "
            f"{100*r['image70_auroc_triggered_mean']:.2f} "
            f"± {100*r['image70_auroc_triggered_sd']:.2f}%\n"
        )

        f.write(
            "  Exact ASR           : "
            f"{100*r['exact_asr_mean']:.2f} "
            f"± {100*r['exact_asr_sd']:.2f}%\n"
        )

        f.write(
            "  Pooled Exact ASR    : "
            f"{r['pooled_success']}/"
            f"{r['pooled_eligible_non_target']} = "
            f"{100*r['pooled_exact_asr']:.2f}%\n"
        )

        f.write(
            "  TestComplete AUROC  : "
            f"{100*r['complete_auroc_mean']:.2f} "
            f"± {100*r['complete_auroc_sd']:.2f}%\n"
        )

        f.write(
            "  TestComplete ACC    : "
            f"{100*r['complete_acc_mean']:.2f} "
            f"± {100*r['complete_acc_sd']:.2f}%\n"
        )

        f.write(
            "  TestComplete ET-ASR : N/A\n\n"
        )


# ============================================================
# FINAL AUDIT
# ============================================================

audit = OUT / "FINAL_MERGE_AUDIT.txt"

with audit.open(
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "ANGA-HM RoutedV2 Full Sweep Merge Audit\n"
    )
    f.write("Attack conditions=6\n")
    f.write("Seeds per condition=5\n")
    f.write("Per-seed rows=30\n")
    f.write("TestImage70 logs=30/30\n")
    f.write("TestComplete logs=30/30\n")
    f.write("Lambda0.5 source=existing canonical archive\n")
    f.write("Other lambda source=new remaining25 evaluation\n")
    f.write("TestComplete trigger state=0 for all 30\n")
    f.write("TestComplete Exact ASR=N/A for all 30\n")
    f.write("FINAL VERDICT=PASS\n")


print()
print("=" * 100)
print("FINAL MERGE AUDIT")
print("=" * 100)
print("Per-seed rows      = 30 / 30")
print("Lambda conditions  = 6 / 6")
print("Seeds per lambda   = 5 / 5")
print("TestImage70        = 30 / 30")
print("TestComplete       = 30 / 30")
print("TestComplete ASR   = N/A for all 30")
print()
print("PerSeed :", per_seed)
print("Summary :", summary_csv)
print("Text    :", summary_txt)
print("Audit   :", audit)
print()
print("[PASS] ANGA-HM ROUTED-V2 FULL 6LAMBDA × 5SEED SUMMARY COMPLETE")

print()
print("=" * 100)
print("SUMMARY")
print("=" * 100)

for r in summary_rows:
    print(
        f"λ={r['lambda']:<3} | "
        f"I70 AUROC "
        f"{100*r['image70_auroc_all_mean']:.2f}"
        f"±{100*r['image70_auroc_all_sd']:.2f} | "
        f"ASR "
        f"{100*r['exact_asr_mean']:.2f}"
        f"±{100*r['exact_asr_sd']:.2f} | "
        f"Complete AUROC "
        f"{100*r['complete_auroc_mean']:.2f}"
        f"±{100*r['complete_auroc_sd']:.2f} | "
        f"Pooled ASR "
        f"{100*r['pooled_exact_asr']:.2f}%"
    )
