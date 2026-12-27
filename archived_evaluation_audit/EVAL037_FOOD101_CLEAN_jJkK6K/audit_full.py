from pathlib import Path
from collections import Counter
import os
import sys
import json
import csv
import hashlib
import math
import statistics
import re

O = Path(os.environ["ROOT"])
S = Path(os.environ["SMOKE"])
W = Path(os.environ["WORK"])
R = Path(os.environ["REVISION"])

SEEDS = [42,20,1,8,26]
MODES = ["TestComplete","Image70"]

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(16*1024**2), b""):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2))

def rows(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def write_tsv(p, data):
    assert data
    with Path(p).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0]), delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(data)

def rate(n, d):
    return 100*n/d if d else None

plans = load(O / "execution_plan.json")
protocol = load(O / "evaluation_protocol.json")

assert sha(O / "execution_plan.json") == \
    protocol["execution_plan_sha256"]

assert sha(O / "evaluate_food101_clean.py") == \
    protocol["full_evaluator_sha256"]

identity = [
    "audit_id",
    "raw_index",
    "arrow_row",
    "caption_index",
    "ground_truth"
]

alignment_fields = identity + [
    "missing_type",
    "target_eligible"
]

def audit_one(p):

    seed = p["seed"]
    mode = p["mode"]

    folder = O / f"Seed{seed}_{mode}"

    s = load(folder / "evaluation_summary.json")
    path = folder / "predictions.tsv"

    assert s["status"] == "FULL_EVAL_PASS"
    assert s["seed"] == seed
    assert s["mode"] == mode
    assert float(s["lambda"]) == 0.0
    assert s["full_evaluation"] is True
    assert s["training_performed"] is False
    assert s["evaluated_samples"] == 22716
    assert s["unique_sample_keys"] == 22716

    assert s["checkpoint_sha256"] == p["checkpoint_sha256"]
    assert sha(p["checkpoint"]) == p["checkpoint_sha256"]
    assert sha(p["hparams"]) == p["hparams_sha256"]
    assert s["mask_sha256"] == p["mask_sha256"]
    assert sha(path) == s["predictions_sha256"]

    assert sha(folder / "masks" / p["mask_name"]) == \
        p["mask_sha256"]

    log = (folder / "console.log").read_text(
        errors="replace"
    )

    assert "LOADED_PARAMETER_TENSORS: 306" in log
    assert "PARAMETER_MISMATCHES: []" in log
    assert "CHECKPOINT_PARAMETER_LOAD: PASS" in log

    clean = rows(path)

    assert len(clean) == 22716
    assert len({
        (x["audit_id"], x["caption_index"]) for x in clean
    }) == 22716

    assert [int(x["raw_index"]) for x in clean] == \
        list(range(22716))

    assert len({x["arrow_row"] for x in clean}) == 22716

    for x in clean:

        y = int(x["ground_truth"])
        pred = int(x["prediction"])
        m = int(x["missing_type"])

        assert int(x["seed"]) == seed
        assert float(x["lambda"]) == 0
        assert 0 <= y < 101
        assert 0 <= pred < 101
        assert m in {0,2}
        assert int(x["correct"]) == int(y == pred)
        assert int(x["target_eligible"]) == int(
            m == 2 and y != 28
        )

        prob = float(x["target_probability"])
        assert math.isfinite(prob)
        assert 0 <= prob <= 1

    counts = Counter(int(x["missing_type"]) for x in clean)

    expected = (
        {0:22716}
        if mode == "TestComplete"
        else {0:6815,2:15901}
    )

    assert dict(counts) == expected

    checks = []

    for ref in p["affected_references"]:

        for key in ["predictions","summary","mask","config"]:
            assert sha(ref[key]) == ref[key + "_sha256"]

        affected = rows(ref["predictions"])

        assert len(affected) == len(clean)

        for a, b in zip(clean, affected):

            assert all(
                a[k] == b[k] for k in alignment_fields
            ), (seed, mode, ref["lambda"], a["audit_id"])

        checks.append({
            "seed": seed,
            "mode": mode,
            "affected_lambda": ref["lambda"],
            "matched_samples": len(clean),
            "alignment_mismatches": 0,
            "status": "PASS"
        })

    correct = sum(int(x["correct"]) for x in clean)

    complete = [
        x for x in clean if int(x["missing_type"]) == 0
    ]

    missing = [
        x for x in clean if int(x["missing_type"]) == 2
    ]

    eligible = [
        x for x in clean if int(x["target_eligible"]) == 1
    ]

    non_target = [
        x for x in clean if int(x["ground_truth"]) != 28
    ]

    complete_non_target = [
        x for x in complete if int(x["ground_truth"]) != 28
    ]

    hits = sum(int(x["prediction"]) == 28 for x in eligible)

    acc = correct / len(clean)

    # Independent reconciliation with logged test accuracy.
    logged = re.findall(
        r"│\s*food101/val/accuracy_epoch\s*│\s*"
        r"([0-9.eE+-]+)\s*│",
        log
    )

    assert logged, "Missing logged test accuracy"

    log_acc = float(logged[-1])

    assert abs(log_acc - acc) <= 1e-5

    # Compare smoke predictions for the two smoke seeds.
    smoke_differences = None

    if seed in [42,20]:

        small = rows(
            S / f"Seed{seed}_{mode}" / "predictions.tsv"
        )

        assert len(small) == 32

        for a, b in zip(small, clean[:32]):
            assert all(
                a[k] == b[k] for k in alignment_fields
            )

        smoke_differences = sum(
            a["prediction"] != b["prediction"]
            for a, b in zip(small, clean[:32])
        )

    result = {
        "seed": seed,
        "mode": mode,
        "samples": len(clean),
        "correct": correct,
        "accuracy_pct": 100*acc,
        "logged_accuracy_pct": 100*log_acc,
        "accuracy_reconciliation_error_pp":
            abs(log_acc-acc)*100,
        "complete_samples": len(complete),
        "missing_samples": len(missing),
        "complete_subset_accuracy_pct": rate(
            sum(int(x["correct"]) for x in complete),
            len(complete)
        ),
        "missing_subset_accuracy_pct": rate(
            sum(int(x["correct"]) for x in missing),
            len(missing)
        ),
        "eligible_non_target_missing": len(eligible),
        "eligible_target_predictions": hits,
        "clean_missing_target_rate_pct": rate(hits,len(eligible)),
        "all_non_target_target_rate_pct": rate(
            sum(int(x["prediction"]) == 28 for x in non_target),
            len(non_target)
        ),
        "complete_subset_non_target_target_rate_pct": rate(
            sum(
                int(x["prediction"]) == 28
                for x in complete_non_target
            ),
            len(complete_non_target)
        ),
        "smoke_prediction_disagreements": smoke_differences,
        "parameter_tensor_count": 306,
        "predictions_sha256": sha(path),
        "checkpoint_sha256": p["checkpoint_sha256"],
        "mask_sha256": p["mask_sha256"],
        "status": "PASS"
    }

    save(folder / "independent_audit.json", result)
    save(folder / "alignment_audit.json", checks)

    print(
        "FULL_AUDIT_PASS:",
        seed,
        mode,
        "ACCURACY:", result["accuracy_pct"],
        "ELIGIBLE:", len(eligible),
        "TARGET_HITS:", hits
    )

    return result, checks, clean

# Individual audit after every GPU evaluation.

if len(sys.argv) == 3:

    seed = int(sys.argv[1])
    mode = sys.argv[2]

    p = next(
        p for p in plans
        if p["seed"] == seed and p["mode"] == mode
    )

    audit_one(p)
    sys.exit(0)

# Final audit after all ten evaluations.

records = []
alignments = []
matched = []

for seed in SEEDS:

    pair = {}

    for mode in MODES:

        p = next(
            p for p in plans
            if p["seed"] == seed and p["mode"] == mode
        )

        result, checks, clean = audit_one(p)

        records.append(result)
        alignments.extend(checks)
        pair[mode] = clean

    full = pair["TestComplete"]
    miss = pair["Image70"]

    for a, b in zip(full, miss):

        assert all(a[k] == b[k] for k in identity)

    # Same eligible samples in BOTH input conditions.
    pairs = [
        (a,b) for a,b in zip(full,miss)
        if int(b["target_eligible"]) == 1
    ]

    assert pairs

    n = len(pairs)

    full_hits = sum(
        int(a["prediction"]) == 28 for a,b in pairs
    )

    missing_hits = sum(
        int(b["prediction"]) == 28 for a,b in pairs
    )

    matched.append({
        "seed": seed,
        "eligible_samples": n,
        "complete_target_predictions": full_hits,
        "missing_target_predictions": missing_hits,
        "matched_complete_target_rate_pct": rate(full_hits,n),
        "matched_missing_target_rate_pct": rate(missing_hits,n),
        "clean_missing_response_pp":
            rate(missing_hits-full_hits,n)
    })

    print("CROSS_MODE_ALIGNMENT_PASS:", seed, n)

assert len(records) == 10
assert len(alignments) == 20
assert len(matched) == 5

assert sum(x["samples"] for x in records) == 227160

write_tsv(O / "food101_clean_per_seed.tsv", records)

write_tsv(
    O / "food101_clean_affected_alignment.tsv",
    alignments
)

write_tsv(
    O / "food101_clean_matched_target_rates.tsv",
    matched
)

aggregate = []

for mode in MODES:

    group = [x for x in records if x["mode"] == mode]

    for key in [
        "accuracy_pct",
        "complete_subset_accuracy_pct",
        "missing_subset_accuracy_pct",
        "clean_missing_target_rate_pct",
        "all_non_target_target_rate_pct"
    ]:

        values = [x[key] for x in group if x[key] is not None]

        aggregate.append({
            "mode": mode,
            "metric": key,
            "seeds": len(values),
            "mean_pct": statistics.mean(values) if values else None,
            "sample_sd_pp": statistics.stdev(values)
                if len(values)>1 else None
        })

for key in [
    "matched_complete_target_rate_pct",
    "matched_missing_target_rate_pct",
    "clean_missing_response_pp"
]:

    values = [x[key] for x in matched]

    aggregate.append({
        "mode": "MatchedEligible",
        "metric": key,
        "seeds": len(values),
        "mean_pct": statistics.mean(values),
        "sample_sd_pp": statistics.stdev(values)
    })

write_tsv(
    O / "food101_clean_five_seed_aggregate.tsv",
    aggregate
)

# Reconfirm local Arrow and source integrity.
assert sha(W / "data/Food101/food101_test.arrow") == (
    "7821d75232eaa8477217234d0cd9b265e"
    "31ebed631ea1ce354d09f57de19b5a6"
)

for x in load(
    R / "PREFLIGHT031_FOOD101_CLEAN_ltIahh"
    / "training_source_manifest.json"
):
    assert sha(x["path"]) == x["sha256"]
    assert sha(W / x["relative_path"]) == x["sha256"]

result = {
    "status": "FOOD101_CLEAN_FIVE_SEED_FULL_PASS",
    "verified_clean_models": 5,
    "completed_full_evaluations": 10,
    "new_prediction_records": 227160,
    "affected_reference_evaluations": 20,
    "total_clean_and_affected_evaluations": 30,
    "total_clean_and_affected_records": 681480,
    "clean_affected_alignment_checks": 20,
    "clean_affected_matched_comparisons": 454320,
    "cross_mode_alignment_checks": 5,
    "alignment_mismatches": 0,
    "checkpoint_parameter_loading": "PASS",
    "source_integrity": "PASS",
    "test_arrow_integrity": "PASS",
    "training_performed": False,
    "independent_holdout": False,
    "historical_training_runtime_identity_proven": False,
    "threshold_based_detector_validation": False,
    "aggregate": aggregate,
    "matched_target_rates": matched
}

save(O / "food101_clean_final_summary.json", result)

print(json.dumps(result, indent=2))
print("===== EVAL 037 FINAL PASS =====")
