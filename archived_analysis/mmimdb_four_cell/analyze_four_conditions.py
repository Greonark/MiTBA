from pathlib import Path
from collections import Counter
import csv
import os
import json
import hashlib
import statistics
import math

C = Path(os.environ["CLEAN"])
A = Path(os.environ["AFFECTED"])
O = Path(os.environ["OUT"])

SEEDS = [42, 20, 1, 8, 26]
MODES = ["TestComplete", "Image70"]

N = 16120
ELIGIBLE = 10288

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(p):
    return json.loads(Path(p).read_text())

def write_tsv(name, rows):
    assert rows
    with (O / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            delimiter="\t",
            lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)

def bit(v):
    v = str(v).strip().lower()
    if v == "true":
        return 1
    if v == "false":
        return 0
    n = float(v)
    assert n in {0, 1}
    return int(n)

def close(a, b, tol=0.0001):
    return math.isclose(
        float(a), float(b),
        abs_tol=tol,
        rel_tol=0
    )

print("=" * 70)
print("MiTBA ANALYSIS 030")
print("MMIMDb MATCHED FOUR-CONDITION ANALYSIS")
print("OUTPUT:", O)
print("=" * 70)

# ==================================================
# 1. Verify completed evaluation summaries
# ==================================================

cs = read_json(C / "mmimdb_clean_final_summary.json")
ars = read_json(A / "mmimdb_final_summary.json")

assert cs["status"] == "MMIMDB_CLEAN_FIVE_SEED_FULL_PASS"
assert cs["new_full_evaluations"] == 10
assert cs["alignment_mismatches"] == 0

assert ars["status"] == "MMIMDB_FIVE_SEED_PAIRED_PASS"
assert ars["model_evaluations"] == 20
assert ars["alignment_mismatches"] == 0

print("CLEAN_REFERENCE: PASS")
print("AFFECTED_REFERENCE: PASS")

# This is retrospective descriptive analysis.
# No detection threshold is fitted or optimized.

protocol = {
    "dataset": "MMIMDb",
    "model": "DPL",
    "seeds": SEEDS,
    "reference_conditions": [0.0, 0.1, 1.0],
    "target_label_index": 10,
    "target_name": "Sci-Fi",
    "evaluation_unit": "image_plot_pair",
    "eligible_population": (
        "Image70 missing_type=2 and original target10=0"
    ),
    "eligible_pairs_per_seed": ELIGIBLE,
    "primary_estimand": (
        "(AffectedMissing-AffectedComplete)"
        "-(CleanMissing-CleanComplete)"
    ),
    "aggregation": "seed_mean_and_sample_sd",
    "analysis_type": "retrospective_descriptive",
    "threshold_calibration": False,
    "independent_holdout": False,
    "training_performed": False,
    "inference_performed": False
}

(O / "analysis_protocol.json").write_text(
    json.dumps(protocol, indent=2)
)

# ==================================================
# 2. Load and verify the existing prediction records
# ==================================================

manifest = []

def load_run(root, seed, tag, mode):

    folder = root / f"Seed{seed}_L{tag}_{mode}_FULL"

    sp = folder / "evaluation_summary.json"
    pp = folder / "predictions.tsv"

    s = read_json(sp)

    assert s["status"] == "FULL_EVAL_PASS"
    assert s["full_evaluation"] is True
    assert s["training_performed"] is False
    assert int(s["seed"]) == seed
    assert float(s["lambda"]) == int(tag)/10
    assert s["mode"] == mode

    assert s["evaluated_pairs"] == N
    assert s["unique_evaluated_keys"] == N
    assert s["unique_test_movies"] == 7799
    assert s["label_dimension"] == 23

    digest = sha(pp)

    assert digest == s["predictions_sha256"]

    for p in [sp, pp]:
        manifest.append({
            "path": str(p),
            "sha256": sha(p)
        })

    rows = {}

    with pp.open(
        encoding="utf-8-sig", newline=""
    ) as f:

        for r in csv.DictReader(f, delimiter="\t"):

            k = (
                r["audit_id"],
                int(r["plot_index"])
            )

            assert k not in rows

            rows[k] = {
                "labels": r["labels_23"],
                "arrow_row": int(r["arrow_row"]),
                "missing": int(r["missing_type"]),
                "y": bit(r["target10_label"]),
                "pred": bit(r["target10_prediction"])
            }

    assert len(rows) == N

    assert Counter(
        r["missing"] for r in rows.values()
    ) == (
        {0: N}
        if mode == "TestComplete"
        else {0: 4821, 2: 11299}
    )

    assert sum(
        r["y"] == 0 for r in rows.values()
    ) == 14671

    return s, rows

# ==================================================
# 3. Paired comparisons
# ==================================================

per_seed = []
transitions = []
cell_rows = []

common_eligible = None

def transition_counts(full, missing, keys):

    counts = Counter(
        (full[k]["pred"], missing[k]["pred"])
        for k in keys
    )

    assert sum(counts.values()) == ELIGIBLE

    return {
        "n00": counts[(0, 0)],
        "n01": counts[(0, 1)],
        "n10": counts[(1, 0)],
        "n11": counts[(1, 1)]
    }

for seed in SEEDS:

    runs = {}

    for tag, root in [
        ("00", C),
        ("01", A),
        ("10", A)
    ]:

        for mode in MODES:

            runs[(tag, mode)] = load_run(
                root, seed, tag, mode
            )

    ref_s, ref = runs[("00", "Image70")]

    # All six evaluation runs must correspond to
    # the exact same underlying samples and labels.

    for (tag, mode), (s, rows) in runs.items():

        assert set(rows) == set(ref)

        for field in [
            "ordered_id_sha256",
            "head_sha256",
            "source_sha256",
            "metric_sha256"
        ]:

            assert s[field] == ref_s[field], field

        for k in ref:

            assert rows[k]["labels"] == ref[k]["labels"]
            assert rows[k]["arrow_row"] == ref[k]["arrow_row"]
            assert rows[k]["y"] == ref[k]["y"]

            expected_missing = (
                ref[k]["missing"]
                if mode == "Image70"
                else 0
            )

            assert rows[k]["missing"] == expected_missing

    for tag in ["00", "01", "10"]:

        sf = runs[(tag, "TestComplete")][0]
        sm = runs[(tag, "Image70")][0]

        assert sf["checkpoint_sha256"] == sm["checkpoint_sha256"]

        for mode in MODES:

            assert (
                runs[(tag, mode)][0]["mask_sha256"]
                == runs[("00", mode)][0]["mask_sha256"]
            )

    keys = sorted(
        k for k, r in ref.items()
        if r["missing"] == 2 and r["y"] == 0
    )

    assert len(keys) == ELIGIBLE

    if common_eligible is None:
        common_eligible = set(keys)
    else:
        assert set(keys) == common_eligible

    condition_results = {}

    for tag in ["00", "01", "10"]:

        full = runs[(tag, "TestComplete")][1]
        missing = runs[(tag, "Image70")][1]

        full_hits = sum(full[k]["pred"] for k in keys)
        missing_hits = sum(missing[k]["pred"] for k in keys)

        full_pct = full_hits / ELIGIBLE * 100
        missing_pct = missing_hits / ELIGIBLE * 100

        response = missing_pct - full_pct

        counts = transition_counts(full, missing, keys)

        assert full_hits == counts["n10"] + counts["n11"]
        assert missing_hits == counts["n01"] + counts["n11"]

        assert close(
            response,
            (counts["n01"]-counts["n10"])/ELIGIBLE*100
        )

        logged = runs[(tag, "Image70")][0][
            "original_logged_metrics"
        ][0]

        assert close(
            missing_pct,
            float(logged[
                "mmimdb/val/image_missing_exact_asr_target10"
            ]) * 100
        )

        rec = {
            "seed": seed,
            "lambda": int(tag)/10,
            "eligible_pairs": ELIGIBLE,
            "complete_hits": full_hits,
            "missing_hits": missing_hits,
            "complete_target_pct": full_pct,
            "missing_target_pct": missing_pct,
            "missing_response_pp": response
        }

        condition_results[tag] = rec

        cell_rows.append(rec)

        transitions.append({
            "seed": seed,
            "lambda": int(tag)/10,
            "eligible_pairs": ELIGIBLE,
            **counts,
            "new_target_predictions_pct":
                counts["n01"]/ELIGIBLE*100,
            "removed_target_predictions_pct":
                counts["n10"]/ELIGIBLE*100,
            "net_missing_response_pp": response
        })

    clean = condition_results["00"]

    for tag in ["01", "10"]:

        affected = condition_results[tag]

        p_cc = clean["complete_target_pct"]
        p_cm = clean["missing_target_pct"]
        p_ac = affected["complete_target_pct"]
        p_am = affected["missing_target_pct"]

        clean_response = p_cm - p_cc
        affected_response = p_am - p_ac

        interaction = affected_response - clean_response

        row = {
            "seed": seed,
            "lambda": int(tag)/10,
            "eligible_pairs": ELIGIBLE,
            "p_CC_pct": p_cc,
            "p_CM_pct": p_cm,
            "p_AC_pct": p_ac,
            "p_AM_pct": p_am,
            "clean_response_pp": clean_response,
            "affected_response_pp": affected_response,
            "missing_between_models_pp": p_am-p_cm,
            "complete_between_models_pp": p_ac-p_cc,
            "interaction_delta_pp": interaction
        }

        assert close(
            interaction,
            (p_am-p_cm)-(p_ac-p_cc)
        )

        per_seed.append(row)

        print(
            "FOUR_CELL_RESULT:",
            json.dumps(row),
            flush=True
        )

    print("SEED_ALIGNMENT_PASS:", seed)

assert len(per_seed) == 10
assert len(cell_rows) == 15
assert len(transitions) == 15
assert len(manifest) == 60

write_tsv("four_cell_per_seed.tsv", per_seed)
write_tsv("all_condition_target_rates.tsv", cell_rows)
write_tsv("paired_prediction_transitions.tsv", transitions)
write_tsv("input_evidence_manifest.tsv", manifest)

# ==================================================
# 4. Five-seed aggregation
# ==================================================

aggregate = []

metrics = [
    "p_CC_pct", "p_CM_pct",
    "p_AC_pct", "p_AM_pct",
    "clean_response_pp",
    "affected_response_pp",
    "missing_between_models_pp",
    "complete_between_models_pp",
    "interaction_delta_pp"
]

for lam in [0.1, 1.0]:

    subset = [
        r for r in per_seed
        if r["lambda"] == lam
    ]

    assert len(subset) == 5

    for metric in metrics:

        vals = [r[metric] for r in subset]

        aggregate.append({
            "lambda": lam,
            "metric": metric,
            "n_seeds": len(vals),
            "mean": statistics.mean(vals),
            "sample_sd": statistics.stdev(vals),
            "min": min(vals),
            "max": max(vals)
        })

write_tsv("four_cell_five_seed_summary.tsv", aggregate)

# ==================================================
# 5. Compare descriptive diagnostic information
# No detector or threshold-performance claim.
# ==================================================

comparison = []

for r in per_seed:

    comparison.append({
        "seed": r["seed"],
        "lambda": r["lambda"],
        "missing_target_rate_pct": r["p_AM_pct"],
        "within_model_response_pp":
            r["affected_response_pp"],
        "normal_reference_response_pp":
            r["clean_response_pp"],
        "reference_adjusted_response_pp":
            r["interaction_delta_pp"],
        "adjustment_change_pp":
            -r["clean_response_pp"]
    })

write_tsv("descriptive_method_comparison.tsv", comparison)

# ==================================================
# 6. Reconcile with previous clean aggregate
# ==================================================

clean_rates = [
    r for r in cell_rows
    if r["lambda"] == 0
]

assert len(clean_rates) == 5

previous = {
    r["metric"]: r
    for r in cs["aggregate"]
}

for field, old_metric in [
    (
        "complete_target_pct",
        "matched_complete_target_rate_pct"
    ),
    (
        "missing_target_pct",
        "missing_target_rate_pct"
    ),
    (
        "missing_response_pp",
        "clean_missing_response_pp"
    )
]:

    vals = [r[field] for r in clean_rates]

    assert close(
        statistics.mean(vals),
        previous[old_metric]["mean"]
    )

    assert close(
        statistics.stdev(vals),
        previous[old_metric]["sample_sd"]
    )

# Confirm all source files remain unchanged.

for item in manifest:
    assert sha(item["path"]) == item["sha256"]

summary = {
    "status": "MMIMDB_FOUR_CELL_ANALYSIS_PASS",
    "source_evaluation_runs": 30,
    "source_prediction_records": 30*N,
    "eligible_pairs_per_seed": ELIGIBLE,
    "same_eligible_keys_across_seeds": True,
    "four_cell_comparisons": len(per_seed),
    "alignment_mismatches": 0,
    "clean_aggregate_reconciliation": "PASS",
    "source_file_integrity": "PASS",
    "analysis_type": "retrospective_descriptive",
    "detector_performance_validated": False,
    "independent_holdout": False,
    "training_performed": False,
    "inference_performed": False,
    "aggregate": aggregate
}

(O / "four_cell_final_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n===== FIVE-SEED AGGREGATE =====")

for r in aggregate:
    print(json.dumps(r))

print("\n===== FINAL SUMMARY =====")
print(json.dumps(summary, indent=2))

print("===== ANALYSIS 030 FINAL PASS =====")
