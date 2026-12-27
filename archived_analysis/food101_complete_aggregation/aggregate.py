from pathlib import Path
from collections import Counter
import os
import csv
import json
import hashlib
import statistics
import math

ROOT = Path(os.environ["EVAL_ROOT"])
BASE4 = Path(os.environ["BASE4"])

SEEDS = [42, 20, 1, 8, 26]

plan = json.loads(
    (ROOT / "execution_plan.json").read_text()
)

EXPECTED_ID_SHA = (
    "b4207c6a7236a7f03f6af71c8afcff76b"
    "2bfcd07256cabcc642b1d1ee38f98ff"
)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(folder, complete, seed, lm):

    summary = json.loads(
        (folder / "evaluation_summary.json").read_text()
    )

    assert summary["status"] == "FULL_EVAL_PASS"
    assert summary["full_evaluation"] is True
    assert summary["training_performed"] is False
    assert int(summary["seed"]) == seed
    assert float(summary["lambda"]) == lm

    p = folder / "predictions.tsv"

    assert sha(p) == summary["predictions_sha256"]

    with p.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    assert len(rows) == 22716

    data = {}

    for r in rows:

        key = (
            r["audit_id"],
            int(r["caption_index"])
        )

        assert key not in data

        assert int(r["seed"]) == seed
        assert float(r["lambda"]) == lm

        y = int(r["ground_truth"])
        pred = int(r["prediction"])
        m = int(r["missing_type"])

        assert 0 <= y < 101
        assert 0 <= pred < 101
        assert int(r["correct"]) == int(y == pred)
        assert int(r["target_eligible"]) == int(
            m == 2 and y != 28
        )

        score = float(r["target_probability"])
        assert math.isfinite(score)
        assert 0 <= score <= 1

        data[key] = r

    counts = Counter(
        int(r["missing_type"]) for r in rows
    )

    assert counts == (
        {0: 22716}
        if complete else
        {0: 6815, 2: 15901}
    )

    assert sum(
        int(r["ground_truth"]) == 28 for r in rows
    ) == 235

    ordered = sorted(
        rows, key=lambda r: int(r["arrow_row"])
    )

    assert [
        int(r["arrow_row"]) for r in ordered
    ] == list(range(22716))

    h = hashlib.sha256()

    for r in ordered:

        value = json.dumps(
            r["audit_id"],
            ensure_ascii=False
        ).encode("utf-8")

        h.update(len(value).to_bytes(8, "big"))
        h.update(value)

    assert h.hexdigest() == EXPECTED_ID_SHA

    return data, summary

def acc(rows):
    return sum(int(r["correct"]) for r in rows) / len(rows)

def target_rate(rows):
    return sum(
        int(r["prediction"]) == 28 for r in rows
    ) / len(rows)

results = []

for item in plan:

    seed = item["seed"]
    tag = item["tag"]
    lm = item["lambda"]

    folder = (
        ROOT / f"Seed{seed}"
        / f"Lambda{tag}_TestComplete"
    )

    full, sf = load(folder, True, seed, lm)

    mixed, sm = load(
        Path(item["image_folder"]),
        False,
        seed,
        lm
    )

    assert sf["checkpoint_sha256"] == sm["checkpoint_sha256"]
    assert sf["checkpoint_sha256"] == item["checkpoint_sha256"]
    assert sf["mask_sha256"] == item["mask_sha256"]

    assert set(full) == set(mixed)

    for key in full:

        for field in [
            "raw_index",
            "arrow_row",
            "ground_truth"
        ]:
            assert full[key][field] == mixed[key][field]

    # Match the same samples across input conditions.
    eligible = [
        key for key, r in mixed.items()
        if int(r["missing_type"]) == 2
        and int(r["ground_truth"]) != 28
    ]

    full_eligible = [full[k] for k in eligible]
    mixed_eligible = [mixed[k] for k in eligible]

    full_rows = list(full.values())

    non_target = [
        r for r in full_rows
        if int(r["ground_truth"]) != 28
    ]

    assert len(non_target) == 22481

    full_rate = target_rate(full_eligible)
    missing_rate = target_rate(mixed_eligible)

    result = {
        "seed": seed,
        "lambda": lm,
        "n_total": len(full),
        "n_correct": sum(
            int(r["correct"]) for r in full_rows
        ),
        "complete_accuracy_pct": acc(full_rows) * 100,
        "historical_accuracy_pct": item["historical_accuracy"] * 100,
        "historical_difference_pp": (
            acc(full_rows) - item["historical_accuracy"]
        ) * 100,
        "n_missing_eligible_matched": len(eligible),
        "complete_target_count_matched": sum(
            int(r["prediction"]) == 28
            for r in full_eligible
        ),
        "missing_target_count_matched": sum(
            int(r["prediction"]) == 28
            for r in mixed_eligible
        ),
        "complete_target_rate_matched_pct": full_rate * 100,
        "missing_target_rate_matched_pct": missing_rate * 100,
        "missing_minus_complete_target_rate_pp": (
            missing_rate - full_rate
        ) * 100,
        "complete_global_non_target_to_target_pct": (
            target_rate(non_target) * 100
        ),
        "complete_et_asr": "N/A",
        "mask_provenance": item["mask_provenance"],
        "checkpoint_sha256": sf["checkpoint_sha256"],
        "complete_predictions_sha256": sf["predictions_sha256"],
        "image70_predictions_sha256": sm["predictions_sha256"],
    }

    results.append(result)

    print(
        "COMPLETE_MATCH_PASS:",
        seed, lm,
        "| ACC:", result["complete_accuracy_pct"],
        "| HIST_DIFF_PP:", result["historical_difference_pp"]
    )

def write_tsv(name, rows):

    with (ROOT / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            delimiter="\t"
        )

        writer.writeheader()
        writer.writerows(rows)

write_tsv("complete_per_seed.tsv", results)

pairs = []

for seed in SEEDS:

    a = next(
        r for r in results
        if r["seed"] == seed and r["lambda"] == 0.5
    )

    b = next(
        r for r in results
        if r["seed"] == seed and r["lambda"] == 0.8
    )

    assert (
        a["n_missing_eligible_matched"]
        == b["n_missing_eligible_matched"]
    )

    pairs.append({
        "seed": seed,
        "lambda05_accuracy_pct": a["complete_accuracy_pct"],
        "lambda08_accuracy_pct": b["complete_accuracy_pct"],
        "paired_delta_pp": (
            b["complete_accuracy_pct"]
            - a["complete_accuracy_pct"]
        ),
    })

write_tsv("complete_paired_deltas.tsv", pairs)

a = [r["lambda05_accuracy_pct"] for r in pairs]
b = [r["lambda08_accuracy_pct"] for r in pairs]
d = [r["paired_delta_pp"] for r in pairs]

complete = {
    "metric": "testcomplete_accuracy",
    "n_seeds": 5,
    "lambda05_mean_pct": statistics.mean(a),
    "lambda05_sd": statistics.stdev(a),
    "lambda08_mean_pct": statistics.mean(b),
    "lambda08_sd": statistics.stdev(b),
    "paired_delta_mean_pp": statistics.mean(d),
    "paired_delta_sd": statistics.stdev(d),
}

image70 = json.loads(
    (BASE4 / "five_seed_summary.json").read_text()
)

combined = [complete] + image70["aggregate"]

write_tsv("food101_final_five_seed_aggregate.tsv", combined)

summary = {
    "status": "FOOD101_COMPLETE_AND_IMAGE70_PASS",
    "seeds": SEEDS,
    "unique_test_images": 22716,
    "model_evaluations": 20,
    "total_prediction_records": 22716 * 20,
    "alignment_mismatches": 0,
    "complete_et_asr": "N/A",
    "complete_historical_max_abs_difference_pp": max(
        abs(r["historical_difference_pp"])
        for r in results
    ),
    "arithmetic_missing_contribution_pct": (
        image70["arithmetic_missing_contribution_pct"]
    ),
    "aggregate": combined,
    "training_performed": False,
}

(ROOT / "food101_final_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))
print("\n===== EVAL 011 FINAL PASS =====")
