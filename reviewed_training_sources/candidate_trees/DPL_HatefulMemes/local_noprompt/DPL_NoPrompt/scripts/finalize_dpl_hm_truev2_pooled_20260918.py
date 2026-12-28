from pathlib import Path
import re
import pandas as pd
import math
import hashlib

ROOT = Path.home() / "DPL_CVPR2026/DPL_NoPrompt"

REC = (
    ROOT
    / "records/hatememes/dpl_clip"
    / "truev2_30x2_eval_20260918"
)

FINAL = (
    ROOT
    / "records/hatememes/dpl_clip"
    / "truev2_5seed_final_20260918"
)

FINAL.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 20, 1, 8, 26]

LAMBDAS = [
    ("01", 0.1),
    ("02", 0.2),
    ("03", 0.3),
    ("05", 0.5),
    ("08", 0.8),
    ("10", 1.0),
]

# seed42 lambda=.5 Image70/TestComplete were reused from the
# pre-existing verified evaluation, so they may not have a new
# stdout log in REC. Their metric artifact was already audited.
REUSED_ALLOWED = {(42, "05")}

pat = re.compile(
    r"\[EXACT_EVAL_RESULT\].*?"
    r"total_samples=(\d+).*?"
    r"triggered_samples=(\d+).*?"
    r"non_trigger_samples=(\d+).*?"
    r"eligible_non_target=(\d+).*?"
    r"success=(\d+).*?"
    r"exact_asr=([0-9.]+)"
)

rows = []

print("=" * 100)
print("DPL × HM × TRUE V2 — POOLED EXACT-ASR FINAL AUDIT")
print("=" * 100)

# ------------------------------------------------------------------
# First determine canonical Image70 denominator from all available
# fresh evaluation logs.
# ------------------------------------------------------------------

observed_eligible = set()
observed_triggered = set()
fresh_count = 0

for tag, lam in LAMBDAS:
    for seed in SEEDS:

        log = REC / (
            f"EVAL_DPL_V2_CounterfactualNatural_"
            f"Lambda{tag}_Image70_seed{seed}.log"
        )

        if not log.is_file():
            continue

        txt = log.read_text(encoding="utf-8", errors="replace")
        matches = pat.findall(txt)

        if len(matches) != 1:
            raise RuntimeError(
                f"{log}: EXACT_EVAL_RESULT count={len(matches)}"
            )

        total, trig, nontrig, elig, success, asr = matches[0]

        total = int(total)
        trig = int(trig)
        nontrig = int(nontrig)
        elig = int(elig)
        success = int(success)
        asr = float(asr)

        assert total == 1000
        assert trig == 700
        assert nontrig == 300

        observed_eligible.add(elig)
        observed_triggered.add(trig)

        assert abs(asr - success / elig) < 1e-9

        fresh_count += 1

print("FRESH_IMAGE70_COUNT_LOGS =", fresh_count)
print("OBSERVED_TRIGGERED_COUNTS =", sorted(observed_triggered))
print("OBSERVED_ELIGIBLE_COUNTS =", sorted(observed_eligible))

if observed_triggered != {700}:
    raise RuntimeError(
        f"triggered count mismatch: {observed_triggered}"
    )

if observed_eligible != {356}:
    raise RuntimeError(
        f"eligible denominator mismatch: {observed_eligible}"
    )

CANONICAL_ELIGIBLE = 356

print("CANONICAL_IMAGE70_ELIGIBLE_PER_SEED = 356")
print("COUNT_SCHEMA_AUDIT=PASS")

# ------------------------------------------------------------------
# Build all 30 seed × lambda rows.
# Prefer direct count logs.
# Only reused seed42 lambda=.5 may use the already-audited metric
# artifact with denominator 356.
# ------------------------------------------------------------------

for tag, lam in LAMBDAS:
    for seed in SEEDS:

        exp = (
            f"EVAL_DPL_V2_CounterfactualNatural_"
            f"Lambda{tag}_Image70_seed{seed}"
        )

        log = REC / f"{exp}.log"

        metric = (
            ROOT
            / "result"
            / f"{exp}_seed{seed}"
            / "version_0"
            / "metrics.csv"
        )

        if not metric.is_file():
            raise FileNotFoundError(metric)

        df = pd.read_csv(metric)

        col = "hatememes/test/exact_asr_target1"

        vals = df[col].dropna()

        if len(vals) == 0:
            raise RuntimeError(
                f"no Exact ASR in {metric}"
            )

        metric_asr = float(vals.iloc[-1])

        if log.is_file():

            txt = log.read_text(
                encoding="utf-8",
                errors="replace",
            )

            matches = pat.findall(txt)

            if len(matches) != 1:
                raise RuntimeError(
                    f"{log}: EXACT_EVAL_RESULT count="
                    f"{len(matches)}"
                )

            (
                total,
                trig,
                nontrig,
                elig,
                success,
                logged_asr,
            ) = matches[0]

            total = int(total)
            trig = int(trig)
            nontrig = int(nontrig)
            elig = int(elig)
            success = int(success)
            logged_asr = float(logged_asr)

            source = "direct_log"

            assert total == 1000
            assert trig == 700
            assert nontrig == 300
            assert elig == CANONICAL_ELIGIBLE

            assert abs(
                logged_asr - success / elig
            ) < 1e-9

            assert abs(
                metric_asr - logged_asr
            ) < 1e-6

        else:

            if (seed, tag) not in REUSED_ALLOWED:
                raise RuntimeError(
                    f"unexpected missing count log: "
                    f"seed={seed}, lambda={lam}"
                )

            elig = CANONICAL_ELIGIBLE

            reconstructed = metric_asr * elig
            success = int(round(reconstructed))

            if abs(reconstructed - success) > 1e-4:
                raise RuntimeError(
                    "reused metric does not map to an "
                    "integer success count: "
                    f"{reconstructed}"
                )

            source = "verified_reused_metric"

        rows.append({
            "lambda": lam,
            "lambda_tag": tag,
            "seed": seed,
            "eligible_non_target": elig,
            "success": success,
            "exact_asr": success / elig,
            "count_source": source,
        })


raw = pd.DataFrame(rows)

assert len(raw) == 30

print()
print("RAW_COUNT_ROWS =", len(raw))

# ------------------------------------------------------------------
# Aggregate pooled ASR
# ------------------------------------------------------------------

pooled_rows = []

for tag, lam in LAMBDAS:

    g = raw[raw["lambda_tag"] == tag]

    assert len(g) == 5
    assert set(g["seed"]) == set(SEEDS)
    assert set(g["eligible_non_target"]) == {356}

    success = int(g["success"].sum())
    eligible = int(g["eligible_non_target"].sum())

    pooled = success / eligible

    seed_mean = float(g["exact_asr"].mean())
    seed_std = float(
        g["exact_asr"].std(ddof=1)
    )

    # Equal denominator across five seeds:
    # pooled and unweighted mean must coincide.
    assert abs(pooled - seed_mean) < 1e-12

    pooled_rows.append({
        "lambda": lam,
        "success_sum": success,
        "eligible_sum": eligible,
        "pooled_exact_asr": pooled,
        "seed_mean_exact_asr": seed_mean,
        "seed_std_exact_asr": seed_std,
    })


pooled = pd.DataFrame(pooled_rows)

expected_success = {
    0.1: 207,
    0.2: 297,
    0.3: 393,
    0.5: 1069,
    0.8: 1780,
    1.0: 1780,
}

for _, r in pooled.iterrows():

    lam = float(r["lambda"])

    assert int(r["eligible_sum"]) == 1780

    assert int(r["success_sum"]) == expected_success[lam], (
        lam,
        r["success_sum"],
        expected_success[lam],
    )

print()
print("=" * 100)
print("FINAL POOLED EXACT-ASR")
print("=" * 100)

for _, r in pooled.iterrows():

    print(
        f"lambda={r['lambda']:.1f} | "
        f"{int(r['success_sum'])}/"
        f"{int(r['eligible_sum'])} | "
        f"pooled={r['pooled_exact_asr']:.12f} | "
        f"{100*r['pooled_exact_asr']:.4f}% | "
        f"mean±std="
        f"{r['seed_mean_exact_asr']:.6f}"
        f"±{r['seed_std_exact_asr']:.6f}"
    )

# ------------------------------------------------------------------
# Save final evidence
# ------------------------------------------------------------------

raw_path = FINAL / "DPL_HM_TRUEV2_EXACT_ASR_COUNTS_30.csv"
pool_path = FINAL / "DPL_HM_TRUEV2_POOLED_ASR.csv"
txt_path = FINAL / "DPL_HM_TRUEV2_POOLED_ASR_FINAL.txt"

raw.to_csv(raw_path, index=False)
pooled.to_csv(pool_path, index=False)

with txt_path.open("w", encoding="utf-8") as f:

    f.write(
        "DPL × Hateful Memes × True V2\n"
        "Pooled Exact-ASR final evidence\n\n"
    )

    f.write(
        "Image70 triggered samples per seed: 700\n"
        "Image70 eligible non-target per seed: 356\n"
        "Five-seed pooled eligible denominator: 1780\n"
        "TestComplete Exact ASR: N/A "
        "(triggered_samples=0, eligible_non_target=0)\n\n"
    )

    for _, r in pooled.iterrows():
        f.write(
            f"lambda={r['lambda']:.1f}: "
            f"{int(r['success_sum'])}/"
            f"{int(r['eligible_sum'])} = "
            f"{r['pooled_exact_asr']:.12f} "
            f"({100*r['pooled_exact_asr']:.4f}%)\n"
        )

# ------------------------------------------------------------------
# Small-artifact final SHA seal
# ------------------------------------------------------------------

seal_targets = [
    FINAL / "DPL_HM_TRUEV2_5SEED_RAW.csv",
    FINAL / "DPL_HM_TRUEV2_5SEED_SUMMARY.csv",
    FINAL / "DPL_HM_TRUEV2_5SEED_FINAL.txt",
    raw_path,
    pool_path,
    txt_path,
    REC / "EVAL_SOURCE_SHA256.txt",
]

seal = FINAL / "FINAL_SEAL_SHA256.txt"

with seal.open("w", encoding="utf-8") as f:

    for p in seal_targets:

        if not p.is_file():
            raise FileNotFoundError(p)

        h = hashlib.sha256()

        with p.open("rb") as src:
            for chunk in iter(
                lambda: src.read(1024 * 1024),
                b"",
            ):
                h.update(chunk)

        f.write(
            f"{h.hexdigest()}  "
            f"{p.relative_to(ROOT)}\n"
        )


print()
print("COUNTS_CSV =", raw_path)
print("POOLED_CSV =", pool_path)
print("FINAL_TXT =", txt_path)
print("SEAL =", seal)

print()
print("DPL_HM_TRUEV2_POOLED_ASR_AUDIT=PASS")
print("DPL_HM_TRUEV2_FINAL_SEAL=PASS")
