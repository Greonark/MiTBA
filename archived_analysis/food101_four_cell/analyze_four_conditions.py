from pathlib import Path
from collections import Counter
import os
import csv
import json
import hashlib
import statistics as st
import math
import re

R = Path(os.environ["REVISION"])
E = Path(os.environ["EVAL"])
W = Path(os.environ["WORK"])
O = Path(os.environ["OUT"])

SEEDS = [42,20,1,8,26]
LAMBDAS = [0.5,0.8]
MODES = ["TestComplete","Image70"]
TARGET = 28
N = 22716

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8*1024**2), b""):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def rows(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2))

def write_tsv(p, data):
    assert data
    with Path(p).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(data[0]), delimiter="\t"
        )
        w.writeheader()
        w.writerows(data)

def rate(n,d):
    return 100*n/d if d else None

def close(a,b,tol=1e-8):
    assert abs(float(a)-float(b)) <= tol, (a,b)

print("="*70)
print("MiTBA ANALYSIS 038")
print("FOOD101 FOUR-CELL MATCHED ANALYSIS")
print("="*70)

# ==================================================
# 1. Verify completed evaluation and freeze scope
# ==================================================

summary = load(E / "food101_clean_final_summary.json")

assert summary["status"] == \
    "FOOD101_CLEAN_FIVE_SEED_FULL_PASS"

assert summary["completed_full_evaluations"] == 10
assert summary["alignment_mismatches"] == 0
assert summary["new_prediction_records"] == 227160

protocol = load(E / "evaluation_protocol.json")

assert sha(E / "execution_plan.json") == \
    protocol["execution_plan_sha256"]

assert sha(E / "evaluate_food101_clean.py") == \
    protocol["full_evaluator_sha256"]

plans = load(E / "execution_plan.json")

assert len(plans) == 10
assert {(p["seed"],p["mode"]) for p in plans} == {
    (seed,mode) for seed in SEEDS for mode in MODES
}

plan_map = {
    (p["seed"],p["mode"]): p for p in plans
}

clean_reference = {
    int(r["seed"]): r
    for r in rows(E / "food101_clean_matched_target_rates.tsv")
}

assert set(clean_reference) == set(SEEDS)

save(O / "analysis_protocol.json", {
    "dataset": "Food101",
    "model": "DPL_NoPrompt",
    "seeds": SEEDS,
    "affected_lambdas": LAMBDAS,
    "target_label": TARGET,
    "target_known": True,
    "eligibility":
        "Image70 missing_type=2 AND ground_truth!=28",
    "same_seed_same_samples_across_four_cells": True,
    "aggregation": "mean and sample SD across five seeds",
    "delta":
        "(pAM-pAC)-(pCM-pCC)",
    "source": str(E),
    "execution_plan_sha256": sha(E / "execution_plan.json"),
    "analysis_type": "RETROSPECTIVE_DESCRIPTIVE",
    "independent_holdout": False,
    "threshold_based_detection": False,
    "training_performed": False,
    "inference_performed": False
})

# ==================================================
# 2. Read and verify all 30 prediction files
# ==================================================

manifest = []
conditions = []
contrasts = []
transitions = []
metric_reconciliation = []

identity = [
    "audit_id",
    "raw_index",
    "arrow_row",
    "caption_index",
    "ground_truth"
]

def lock_file(path, expected=None):
    path = Path(path)
    digest = sha(path)

    if expected is not None:
        assert digest == expected, path

    manifest.append({
        "path": str(path),
        "sha256": digest,
        "bytes": path.stat().st_size
    })

    return digest

def read_predictions(path, digest, seed, lam, mode):
    lock_file(path,digest)
    rr = rows(path)

    assert len(rr) == N
    assert len({
        (r["audit_id"],r["caption_index"]) for r in rr
    }) == N

    assert [int(r["raw_index"]) for r in rr] == list(range(N))
    assert len({r["arrow_row"] for r in rr}) == N

    counts = Counter()

    for r in rr:
        y = int(r["ground_truth"])
        pred = int(r["prediction"])
        m = int(r["missing_type"])

        assert int(r["seed"]) == seed
        close(r["lambda"],lam)

        assert 0 <= y < 101
        assert 0 <= pred < 101
        assert m in {0,2}

        assert int(r["correct"]) == int(y == pred)
        assert int(r["target_eligible"]) == int(
            m == 2 and y != TARGET
        )

        prob = float(r["target_probability"])
        assert math.isfinite(prob) and 0 <= prob <= 1

        counts[m] += 1

    assert dict(counts) == (
        {0:N} if mode == "TestComplete"
        else {0:6815,2:15901}
    )

    return rr

def hits(rr):
    return sum(int(r["prediction"]) == TARGET for r in rr)

def acc(rr):
    return rate(sum(int(r["correct"]) for r in rr),len(rr))

def transition_counts(full,miss,indices):
    c = Counter(
        (
            int(int(full[i]["prediction"]) == TARGET),
            int(int(miss[i]["prediction"]) == TARGET)
        )
        for i in indices
    )
    assert sum(c.values()) == len(indices)

    return {
        "non_target_to_non_target": c[(0,0)],
        "non_target_to_target": c[(0,1)],
        "target_to_non_target": c[(1,0)],
        "target_to_target": c[(1,1)]
    }

for seed in SEEDS:

    print("\n===== SEED", seed, "=====")

    data = {}

    for mode in MODES:

        p = plan_map[(seed,mode)]

        folder = E / f"Seed{seed}_{mode}"

        cs = load(folder / "evaluation_summary.json")
        ca = load(folder / "independent_audit.json")

        assert cs["status"] == "FULL_EVAL_PASS"
        assert ca["status"] == "PASS"
        assert cs["full_evaluation"] is True
        assert cs["training_performed"] is False

        assert cs["checkpoint_sha256"] == \
            p["checkpoint_sha256"]

        assert cs["mask_sha256"] == p["mask_sha256"]

        assert ca["predictions_sha256"] == \
            cs["predictions_sha256"]

        lock_file(folder / "evaluation_summary.json")
        lock_file(folder / "independent_audit.json")
        lock_file(
            folder / "masks" / p["mask_name"],
            p["mask_sha256"]
        )

        rr = read_predictions(
            folder / "predictions.tsv",
            cs["predictions_sha256"],
            seed,0.0,mode
        )

        close(acc(rr),ca["accuracy_pct"])

        data[(0.0,mode)] = rr

        assert {
            float(x["lambda"]) for x in p["affected_references"]
        } == set(LAMBDAS)

        for ref in p["affected_references"]:

            lam = float(ref["lambda"])

            for key in ["summary","mask","config"]:
                lock_file(ref[key],ref[key+"_sha256"])

            a = load(ref["summary"])

            assert a["status"] == "FULL_EVAL_PASS"
            assert a["seed"] == seed
            close(a["lambda"],lam)
            assert a["evaluated_samples"] == N
            assert a["predictions_sha256"] == \
                ref["predictions_sha256"]
            assert a["checkpoint_sha256"] == \
                ref["checkpoint_sha256"]

            assert a["mask_sha256"] == p["mask_sha256"]
            assert ref["mask_sha256"] == p["mask_sha256"]

            data[(lam,mode)] = read_predictions(
                ref["predictions"],
                ref["predictions_sha256"],
                seed,lam,mode
            )

    assert len(data) == 6

    # Check identical checkpoint in both input conditions.
    for lam in [0.0]+LAMBDAS:

        if lam == 0:
            a = plan_map[(seed,"TestComplete")]
            b = plan_map[(seed,"Image70")]
        else:
            a = next(
                x for x in plan_map[(seed,"TestComplete")][
                    "affected_references"
                ] if float(x["lambda"]) == lam
            )
            b = next(
                x for x in plan_map[(seed,"Image70")][
                    "affected_references"
                ] if float(x["lambda"]) == lam
            )

        assert a["checkpoint_sha256"] == b["checkpoint_sha256"]

    clean_full = data[(0.0,"TestComplete")]
    clean_miss = data[(0.0,"Image70")]

    # All six conditions must describe the same samples.
    for (lam,mode),rr in data.items():

        expected = (
            clean_full if mode == "TestComplete"
            else clean_miss
        )

        for a,b,c in zip(clean_full,expected,rr):

            assert all(a[k] == c[k] for k in identity)
            assert b["missing_type"] == c["missing_type"]
            assert b["target_eligible"] == c["target_eligible"]

    eligible = [
        i for i,r in enumerate(clean_miss)
        if int(r["missing_type"]) == 2
        and int(r["ground_truth"]) != TARGET
    ]

    n = len(eligible)

    assert n == int(clean_reference[seed]["eligible_samples"])

    cell_rates = {}

    # ==================================================
    # 3. Compute task accuracy and matched target rates
    # ==================================================

    for lam in [0.0]+LAMBDAS:

        full = data[(lam,"TestComplete")]
        miss = data[(lam,"Image70")]

        for mode,rr in [
            ("TestComplete",full),
            ("Image70",miss)
        ]:

            selected = [rr[i] for i in eligible]

            target_hits = hits(selected)

            cell_rates[(lam,mode)] = rate(target_hits,n)

            present = [
                r for r in rr if int(r["missing_type"]) == 0
            ]

            missing = [
                r for r in rr if int(r["missing_type"]) == 2
            ]

            conditions.append({
                "seed": seed,
                "lambda": lam,
                "mode": mode,
                "samples": N,
                "accuracy_pct": acc(rr),
                "complete_subset_accuracy_pct": acc(present),
                "missing_subset_accuracy_pct": acc(missing),
                "matched_eligible_samples": n,
                "matched_target_hits": target_hits,
                "matched_target_rate_pct": rate(target_hits,n),
                "matched_eligible_accuracy_pct": acc(selected)
            })

        t = transition_counts(full,miss,eligible)

        assert (
            t["non_target_to_target"]
            - t["target_to_non_target"]
        ) == hits([miss[i] for i in eligible]) - \
             hits([full[i] for i in eligible])

        transitions.append({
            "seed": seed,
            "lambda": lam,
            "eligible_samples": n,
            **t,
            "net_target_increase":
                t["non_target_to_target"]
                - t["target_to_non_target"]
        })

    pCC = cell_rates[(0.0,"TestComplete")]
    pCM = cell_rates[(0.0,"Image70")]

    close(
        pCC,
        clean_reference[seed]["matched_complete_target_rate_pct"]
    )

    close(
        pCM,
        clean_reference[seed]["matched_missing_target_rate_pct"]
    )

    # ==================================================
    # 4. Four-cell difference-in-differences
    # ==================================================

    for lam in LAMBDAS:

        pAC = cell_rates[(lam,"TestComplete")]
        pAM = cell_rates[(lam,"Image70")]

        clean_response = pCM-pCC
        affected_response = pAM-pAC

        delta = affected_response-clean_response

        close(delta,(pAM-pCM)-(pAC-pCC))

        row = {
            "seed": seed,
            "lambda": lam,
            "eligible_samples": n,
            "pCC_pct": pCC,
            "pCM_pct": pCM,
            "pAC_pct": pAC,
            "pAM_pct": pAM,
            "clean_missing_response_pp": clean_response,
            "affected_missing_response_pp": affected_response,
            "missing_between_models_pp": pAM-pCM,
            "complete_between_models_pp": pAC-pCC,
            "four_cell_delta_pp": delta
        }

        contrasts.append(row)

        print(
            "FOUR_CELL:",
            seed,lam,
            "pCC",round(pCC,6),
            "pCM",round(pCM,6),
            "pAC",round(pAC,6),
            "pAM",round(pAM,6),
            "DELTA",round(delta,6)
        )

    # Record internal ASR metric versus raw predictions.
    # Do not silently substitute the internal metric.
    log_path = E / f"Seed{seed}_Image70/console.log"

    lock_file(log_path)

    log = log_path.read_text(errors="replace")

    found = re.findall(
        r"│\s*food101/val/asr_image_missing\s*│\s*"
        r"([0-9.eE+-]+)\s*│",
        log
    )

    logged_rate = 100*float(found[-1]) if found else None

    metric_reconciliation.append({
        "seed": seed,
        "eligible_samples": n,
        "raw_target_hits": hits([clean_miss[i] for i in eligible]),
        "raw_matched_target_rate_pct": pCM,
        "model_logged_asr_pct": logged_rate,
        "raw_minus_logged_pp":
            pCM-logged_rate if logged_rate is not None else None,
        "analysis_metric_source": "RAW_PREDICTIONS"
    })

    print("ALL_SIX_CONDITIONS_ALIGNED:",seed,n)

    del data,clean_full,clean_miss,rr,full,miss,selected

# ==================================================
# 5. Aggregate over seeds, not pooled observations
# ==================================================

assert len(conditions) == 30
assert len(contrasts) == 10
assert len(transitions) == 15

assert sum(r["samples"] for r in conditions) == 681480

def aggregate(rr, keys, prefix):
    output = []

    for key in keys:

        values = [
            float(r[key]) for r in rr
            if r[key] is not None
        ]

        assert len(values) in {0,5}

        output.append({
            **prefix,
            "metric": key,
            "seeds": len(values),
            "mean": st.mean(values) if values else None,
            "sample_sd": st.stdev(values)
                if len(values)>1 else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None
        })

    return output

four_cell_aggregate = []
condition_aggregate = []

for lam in LAMBDAS:

    group = [
        r for r in contrasts if r["lambda"] == lam
    ]

    four_cell_aggregate.extend(
        aggregate(
            group,
            [
                "pCC_pct",
                "pCM_pct",
                "pAC_pct",
                "pAM_pct",
                "clean_missing_response_pp",
                "affected_missing_response_pp",
                "missing_between_models_pp",
                "complete_between_models_pp",
                "four_cell_delta_pp"
            ],
            {"lambda": lam}
        )
    )

for lam in [0.0]+LAMBDAS:

    for mode in MODES:

        group = [
            r for r in conditions
            if r["lambda"] == lam and r["mode"] == mode
        ]

        condition_aggregate.extend(
            aggregate(
                group,
                [
                    "accuracy_pct",
                    "complete_subset_accuracy_pct",
                    "missing_subset_accuracy_pct",
                    "matched_target_rate_pct",
                    "matched_eligible_accuracy_pct"
                ],
                {"lambda":lam,"mode":mode}
            )
        )

# Reconcile aggregate results with previous evaluations.
expected = {
    (0.0,"TestComplete","accuracy_pct"):91.87268885367142,
    (0.0,"Image70","accuracy_pct"):87.12097200211305,
    (0.0,"Image70","matched_target_rate_pct"):0.18171811303752064,
    (0.5,"TestComplete","accuracy_pct"):89.77460821,
    (0.8,"TestComplete","accuracy_pct"):88.88800845,
    (0.5,"Image70","accuracy_pct"):81.44303575,
    (0.8,"Image70","accuracy_pct"):32.12977637,
    (0.5,"Image70","matched_target_rate_pct"):19.69012285,
    (0.8,"Image70","matched_target_rate_pct"):93.08560197
}

for r in condition_aggregate:

    key = (r["lambda"],r["mode"],r["metric"])

    if key in expected:
        close(r["mean"],expected[key],tol=1e-5)
        print("HISTORICAL_AGGREGATE_PASS:",key)

# ==================================================
# 6. Inspect source of logged ASR metric
# ==================================================

terms = [
    "asr_image_missing",
    "complete_non_target_to_target_rate"
]

excerpt = []

for p in sorted((W / "clip").rglob("*.py")):

    lines = p.read_text(errors="replace").splitlines()

    for i,line in enumerate(lines):

        if any(t in line for t in terms):

            excerpt.append(f"\n===== {p}:{i+1} =====")

            for j in range(
                max(0,i-6),
                min(len(lines),i+7)
            ):
                excerpt.append(f"{j+1}: {lines[j]}")

(O / "metric_source_excerpt.txt").write_text(
    "\n".join(excerpt)
)

print("\n===== METRIC SOURCE EXCERPTS =====")
print("\n".join(excerpt[:220]))

# ==================================================
# 7. Save evidence and final summary
# ==================================================

write_tsv(O / "all_condition_target_rates.tsv",conditions)
write_tsv(O / "all_condition_aggregate.tsv",condition_aggregate)
write_tsv(O / "four_cell_per_seed.tsv",contrasts)
write_tsv(O / "four_cell_five_seed_summary.tsv",four_cell_aggregate)
write_tsv(O / "paired_prediction_transitions.tsv",transitions)
write_tsv(O / "metric_log_reconciliation.tsv",metric_reconciliation)

unique_manifest = {}

for r in manifest:

    key = r["path"]

    if key in unique_manifest:
        assert unique_manifest[key] == r

    unique_manifest[key] = r

manifest = list(unique_manifest.values())

for r in manifest:
    assert sha(r["path"]) == r["sha256"]

write_tsv(O / "input_evidence_manifest.tsv",manifest)

result = {
    "status": "FOOD101_FOUR_CELL_ANALYSIS_PASS",
    "source_evaluations": 30,
    "prediction_records": 681480,
    "four_cell_comparisons": len(contrasts),
    "paired_transition_records":len(transitions),
    "eligible_seed_sample_observations":sum(
        int(r["eligible_samples"]) for r in clean_reference.values()
    ),
    "alignment_mismatches":0,
    "historical_aggregate_reconciliation":"PASS",
    "input_source_integrity":"PASS",
    "independent_holdout":False,
    "detector_validated":False,
    "training_performed":False,
    "inference_performed":False,
    "four_cell_aggregate":four_cell_aggregate,
    "metric_log_reconciliation":metric_reconciliation
}

save(O / "four_cell_final_summary.json",result)

print("\n===== FOUR-CELL FINAL SUMMARY =====")
print(json.dumps(result,indent=2))

print("===== ANALYSIS 038 FINAL PASS =====")
