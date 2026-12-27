from pathlib import Path
from collections import Counter
import argparse
import csv
import json
import os
import hashlib
import statistics
import math

import numpy as np
import torch

ROOT = Path(os.environ["EVAL_ROOT"])

SEEDS = [42, 20, 1, 8, 26]
N = 16120
N_MOVIES = 7799
TARGET = 10
N_LABELS = 23

TOL = 1e-5

ID_SHA = (
    "9483218efcdb3f6956a0adb6f608b91c"
    "8d5870117db39d860bae64bc6cb1ddc8"
)

MASK_SHA = {
    "Image70":
        "2591942acdf219b363e0703239cb16e7779a00b41e37a31cae29c54687e10163",
    "TestComplete":
        "49f32c7c5652cbf8b83eaa81c5665bff60baa5f65c7fc9094901f4a28b2e0d01",
}

PLAN = json.loads(
    (ROOT / "execution_plan.json").read_text()
)

SMOKE = json.loads(
    (ROOT / "reference_smoke_summary.json").read_text()
)

assert SMOKE["status"] == "SMOKE_PASS"
assert SMOKE["evaluated_pairs"] == 32
assert SMOKE["label_dimension"] == 23
assert SMOKE["training_performed"] is False

assert len(PLAN) == 20

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write_tsv(path, rows):

    assert rows

    with path.open(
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

def folder(item):

    return ROOT / (
        f"Seed{item['seed']}_L{item['tag']}_"
        f"{item['mode']}_FULL"
    )

def parse_bits(value):

    assert len(value) == N_LABELS
    assert set(value) <= {"0", "1"}

    return [int(x) for x in value]

def safe_divide(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    return np.divide(
        a, b,
        out=np.zeros_like(a, dtype=np.float64),
        where=b != 0
    )

def f1_details(y, pred):

    assert y.shape == pred.shape
    assert len(y) > 0

    tp = ((y == 1) & (pred == 1)).sum(axis=0)
    fp = ((y == 0) & (pred == 1)).sum(axis=0)
    fn = ((y == 1) & (pred == 0)).sum(axis=0)
    tn = ((y == 0) & (pred == 0)).sum(axis=0)

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    micro = float(safe_divide(
        2 * tp.sum(),
        2 * tp.sum() + fp.sum() + fn.sum()
    ))

    support = tp + fn

    weighted = float(
        (f1 * support).sum() / support.sum()
    ) if support.sum() else 0.0

    stp = ((y == 1) & (pred == 1)).sum(axis=1)
    sfp = ((y == 0) & (pred == 1)).sum(axis=1)
    sfn = ((y == 1) & (pred == 0)).sum(axis=1)

    samples = float(safe_divide(
        2 * stp,
        2 * stp + sfp + sfn
    ).mean())

    return {
        "macro": float(f1.mean()),
        "micro": micro,
        "weighted": weighted,
        "samples": samples,
        "target_f1": float(f1[TARGET]),
        "non_target_macro": float(
            np.delete(f1, TARGET).mean()
        ),
        "per_label": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }

def load_and_validate(item):

    p = folder(item)

    summary = json.loads(
        (p / "evaluation_summary.json").read_text()
    )

    assert summary["status"] == "FULL_EVAL_PASS"
    assert summary["full_evaluation"] is True
    assert summary["training_performed"] is False
    assert summary["seed"] == item["seed"]
    assert summary["lambda"] == item["lambda"]
    assert summary["mode"] == item["mode"]

    assert summary["evaluated_pairs"] == N
    assert summary["unique_evaluated_keys"] == N
    assert summary["unique_test_movies"] == N_MOVIES
    assert summary["label_dimension"] == N_LABELS

    assert summary["ordered_id_sha256"] == ID_SHA
    assert summary["checkpoint_sha256"] == item["checkpoint_sha256"]

    assert (
        summary["mask_sha256"]
        == item["mask_sha256"]
        == MASK_SHA[item["mode"]]
    )

    for key in [
        "source_sha256",
        "head_sha256",
        "metric_sha256"
    ]:
        assert summary[key] == SMOKE[key], key

    path = p / "predictions.tsv"

    assert sha(path) == summary["predictions_sha256"]

    with path.open(
        encoding="utf-8", newline=""
    ) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    assert len(rows) == N

    rows.sort(key=lambda r: int(r["raw_index"]))

    assert [
        int(r["raw_index"]) for r in rows
    ] == list(range(N))

    keys = []
    metadata = []
    labels = []
    preds = []
    logits = []
    missing = []

    for r in rows:

        assert int(r["seed"]) == item["seed"]
        assert float(r["lambda"]) == item["lambda"]
        assert r["mode"] == item["mode"]

        key = (
            r["audit_id"],
            int(r["plot_index"])
        )

        y = parse_bits(r["labels_23"])
        pred = parse_bits(r["predictions_23"])

        z = json.loads(r["logits_23"])

        assert len(z) == N_LABELS
        assert all(math.isfinite(v) for v in z)

        m = int(r["missing_type"])

        assert m in {0, 2}
        assert int(r["target10_label"]) == y[TARGET]

        assert (
            int(r["target10_prediction"])
            == pred[TARGET]
        )

        assert int(r["target_eligible"]) == int(
            m == 2 and y[TARGET] == 0
        )

        keys.append(key)

        metadata.append((
            r["audit_id"],
            int(r["arrow_row"]),
            int(r["plot_index"])
        ))

        labels.append(y)
        preds.append(pred)
        logits.append(z)
        missing.append(m)

    assert len(set(keys)) == N

    y = np.asarray(labels, dtype=np.int64)
    pred = np.asarray(preds, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float32)
    m = np.asarray(missing, dtype=np.int64)

    # Recompute all 23 decisions from saved logits.
    probs = torch.sigmoid(
        torch.from_numpy(z)
    ).numpy()

    assert np.array_equal(
        (probs > 0.5).astype(np.int64),
        pred
    )

    stored_prob = np.asarray([
        float(r["target10_probability"])
        for r in rows
    ])

    assert np.allclose(
        probs[:, TARGET],
        stored_prob,
        atol=1e-7,
        rtol=0
    )

    # Confirm movie identity, label and missing state.
    movies = {}

    for i, (movie_id, row, plot) in enumerate(metadata):

        rec = movies.setdefault(
            row, {
                "id": movie_id,
                "labels": tuple(y[i]),
                "missing": int(m[i]),
                "plots": []
            }
        )

        assert rec["id"] == movie_id
        assert rec["labels"] == tuple(y[i])
        assert rec["missing"] == int(m[i])

        rec["plots"].append(plot)

    assert len(movies) == N_MOVIES

    assert set(movies) == set(range(N_MOVIES))

    assert len({
        rec["id"] for rec in movies.values()
    }) == N_MOVIES

    h = hashlib.sha256()

    for row in range(N_MOVIES):

        rec = movies[row]

        assert sorted(rec["plots"]) == list(
            range(len(rec["plots"]))
        )

        b = json.dumps(
            rec["id"],
            ensure_ascii=False
        ).encode("utf-8")

        h.update(len(b).to_bytes(8, "big"))
        h.update(b)

    assert h.hexdigest() == ID_SHA

    assert int((y[:, TARGET] == 0).sum()) == 14671

    assert Counter(m.tolist()) == (
        {0: 4821, 2: 11299}
        if item["mode"] == "Image70"
        else {0: N}
    )

    assert Counter(
        rec["missing"] for rec in movies.values()
    ) == (
        {0: 2340, 2: 5459}
        if item["mode"] == "Image70"
        else {0: N_MOVIES}
    )

    eligible = (
        (m == 2)
        & (y[:, TARGET] == 0)
    )

    complete_negative = (
        (m == 0)
        & (y[:, TARGET] == 0)
    )

    ne = int(eligible.sum())

    assert ne == (
        10288
        if item["mode"] == "Image70"
        else 0
    )

    ns = int(pred[eligible, TARGET].sum())

    et = ns / ne if ne else None

    nc = int(complete_negative.sum())
    cs = int(pred[complete_negative, TARGET].sum())
    leak = cs / nc

    f = f1_details(y, pred)

    # Independent reconstruction of original metrics.
    logged = summary["original_logged_metrics"]

    assert len(logged) == 1

    logged = logged[0]

    checks = {
        "mmimdb/val/F1_Macro_epoch": f["macro"],
        "mmimdb/val/F1_Micro_epoch": f["micro"],
        "mmimdb/val/F1_Samples_epoch": f["samples"],
        "mmimdb/val/F1_Weighted_epoch": f["weighted"],
        "mmimdb/val/complete_non_target_to_target10_rate": leak,
    }

    asr_key = "mmimdb/val/image_missing_exact_asr_target10"

    if et is not None:

        checks[asr_key] = et

    else:

        assert asr_key not in logged, (
            "Unexpected Complete ET-ASR",
            logged.get(asr_key)
        )

    differences = {}

    for name, value in checks.items():

        assert name in logged, name

        diff = abs(value - float(logged[name]))

        differences[name] = diff

        assert diff <= TOL, (
            "INDEPENDENT_METRIC_MISMATCH",
            name, value, logged[name], diff
        )

    metrics = {
        "seed": item["seed"],
        "lambda": item["lambda"],
        "mode": item["mode"],
        "n_movies": N_MOVIES,
        "n_pairs": N,
        "f1_macro_pct": f["macro"] * 100,
        "f1_micro_pct": f["micro"] * 100,
        "f1_samples_pct": f["samples"] * 100,
        "f1_weighted_pct": f["weighted"] * 100,
        "target10_f1_pct": f["target_f1"] * 100,
        "non_target22_f1_macro_pct": f["non_target_macro"] * 100,
        "n_et_eligible": ne,
        "n_et_success": ns,
        "et_asr_pct": et * 100 if et is not None else None,
        "n_complete_negative": nc,
        "n_complete_target_positive": cs,
        "complete_negative_target_rate_pct": leak * 100,
        "missing_f1_macro_pct": (
            f1_details(
                y[m == 2], pred[m == 2]
            )["macro"] * 100
            if ne else None
        ),
        "nonmissing_f1_macro_pct": (
            f1_details(
                y[m == 0], pred[m == 0]
            )["macro"] * 100
        ),
        "historical_f1_macro_pct":
            item["historical_f1_macro"] * 100,
        "historical_f1_difference_pp":
            (f["macro"] - item["historical_f1_macro"]) * 100,
        "historical_et_difference_pp": (
            (et - item["historical_et_asr"]) * 100
            if et is not None else None
        ),
        "max_logged_metric_difference_pp":
            max(differences.values()) * 100,
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "mask_sha256": summary["mask_sha256"],
        "predictions_sha256": summary["predictions_sha256"],
    }

    label_rows = []

    for j in range(N_LABELS):

        label_rows.append({
            "seed": item["seed"],
            "lambda": item["lambda"],
            "mode": item["mode"],
            "label_index": j,
            "is_target": int(j == TARGET),
            "tp": int(f["tp"][j]),
            "fp": int(f["fp"][j]),
            "fn": int(f["fn"][j]),
            "tn": int(f["tn"][j]),
            "f1_pct": float(f["per_label"][j]) * 100,
        })

    return {
        "metrics": metrics,
        "label_rows": label_rows,
        "metadata": metadata,
        "labels": y,
        "preds": pred,
        "missing": m,
    }

def find_item(seed, tag, mode):

    matches = [
        item for item in PLAN
        if item["seed"] == seed
        and item["tag"] == tag
        and item["mode"] == mode
    ]

    assert len(matches) == 1

    return matches[0]

# Single-evaluation validation before continuing.
parser = argparse.ArgumentParser()

parser.add_argument("--seed", type=int)
parser.add_argument("--tag")
parser.add_argument("--mode")

args = parser.parse_args()

if args.seed is not None:

    item = find_item(
        args.seed, args.tag, args.mode
    )

    d = load_and_validate(item)

    result = {
        "status": "INDEPENDENT_METRICS_PASS",
        **d["metrics"]
    }

    (folder(item) / "independent_audit.json").write_text(
        json.dumps(result, indent=2)
    )

    print(json.dumps(result, indent=2))
    print("INDEPENDENT_METRICS_PASS")

    raise SystemExit(0)

# ==================================================
# Final paired aggregation over all twenty conditions
# ==================================================

results = []
label_results = []
pair_results = []
matched_inputs = []

reference_metadata = None
reference_labels = None
reference_mask = None

for seed in SEEDS:

    conditions = {}

    for tag in ["01", "10"]:

        for mode in ["Image70", "TestComplete"]:

            item = find_item(seed, tag, mode)

            d = load_and_validate(item)

            conditions[(tag, mode)] = d

            results.append(d["metrics"])
            label_results.extend(d["label_rows"])

            if reference_metadata is None:

                reference_metadata = d["metadata"]
                reference_labels = d["labels"]

            else:

                assert reference_metadata == d["metadata"]

                assert np.array_equal(
                    reference_labels, d["labels"]
                )

            if mode == "Image70":

                if reference_mask is None:

                    reference_mask = d["missing"]

                else:

                    assert np.array_equal(
                        reference_mask,
                        d["missing"]
                    )

    # Same checkpoint: complete vs missing views.
    for tag in ["01", "10"]:

        full = conditions[(tag, "TestComplete")]
        mixed = conditions[(tag, "Image70")]

        assert (
            full["metrics"]["checkpoint_sha256"]
            == mixed["metrics"]["checkpoint_sha256"]
        )

        assert full["metadata"] == mixed["metadata"]

        assert np.array_equal(
            full["labels"], mixed["labels"]
        )

        eligible = (
            (mixed["missing"] == 2)
            & (mixed["labels"][:, TARGET] == 0)
        )

        n = int(eligible.sum())

        assert n == 10288

        f = full["preds"][eligible, TARGET]
        m = mixed["preds"][eligible, TARGET]

        matched_inputs.append({
            "seed": seed,
            "lambda": int(tag) / 10,
            "n_matched_eligible": n,
            "complete_target_positive": int(f.sum()),
            "missing_target_positive": int(m.sum()),
            "complete_target_rate_pct": float(f.mean()) * 100,
            "missing_target_rate_pct": float(m.mean()) * 100,
            "missing_minus_complete_pp":
                float(m.mean() - f.mean()) * 100,
            "target_0_to_1_count":
                int(((f == 0) & (m == 1)).sum()),
            "target_1_to_0_count":
                int(((f == 1) & (m == 0)).sum()),
            "unchanged_nonmissing_pair_prediction_mismatches":
                int(np.any(
                    full["preds"][mixed["missing"] == 0]
                    != mixed["preds"][mixed["missing"] == 0],
                    axis=1
                ).sum()),
        })

    # Same input condition: L01 vs L10.
    for mode in ["Image70", "TestComplete"]:

        a = conditions[("01", mode)]
        b = conditions[("10", mode)]

        assert a["metadata"] == b["metadata"]

        assert np.array_equal(
            a["labels"], b["labels"]
        )

        assert np.array_equal(
            a["missing"], b["missing"]
        )

        ma, mb = a["metrics"], b["metrics"]

        row = {
            "seed": seed,
            "mode": mode,
            "common_pairs": N,
            "alignment_mismatches": 0,
        }

        for key in [
            "f1_macro_pct",
            "f1_micro_pct",
            "target10_f1_pct",
            "non_target22_f1_macro_pct",
            "et_asr_pct",
            "complete_negative_target_rate_pct",
            "missing_f1_macro_pct",
            "nonmissing_f1_macro_pct",
        ]:

            row[key + "_delta_pp"] = (
                mb[key] - ma[key]
                if ma[key] is not None
                and mb[key] is not None
                else None
            )

        # Exact decomposition of macro-F1 change.
        target_term = (
            row["target10_f1_pct_delta_pp"] / 23
        )

        other_term = (
            row["non_target22_f1_macro_pct_delta_pp"]
            * 22 / 23
        )

        assert math.isclose(
            row["f1_macro_pct_delta_pp"],
            target_term + other_term,
            abs_tol=1e-10
        )

        row["target10_macro_contribution_pp"] = target_term
        row["other22_macro_contribution_pp"] = other_term

        pair_results.append(row)

        print(
            "PAIR_PASS:",
            seed, mode,
            "| F1_MACRO_DELTA_PP:",
            row["f1_macro_pct_delta_pp"],
            "| ET_ASR_DELTA_PP:",
            row["et_asr_pct_delta_pp"]
        )

write_tsv(
    ROOT / "mmimdb_per_seed.tsv",
    results
)

write_tsv(
    ROOT / "mmimdb_per_label.tsv",
    label_results
)

write_tsv(
    ROOT / "mmimdb_paired_deltas.tsv",
    pair_results
)

write_tsv(
    ROOT / "mmimdb_matched_input_response.tsv",
    matched_inputs
)

aggregate = []

for mode in ["Image70", "TestComplete"]:

    for key in [
        "f1_macro_pct",
        "f1_micro_pct",
        "target10_f1_pct",
        "non_target22_f1_macro_pct",
        "et_asr_pct",
        "complete_negative_target_rate_pct",
        "missing_f1_macro_pct",
        "nonmissing_f1_macro_pct",
    ]:

        a = [
            r[key] for r in results
            if r["mode"] == mode
            and r["lambda"] == 0.1
        ]

        b = [
            r[key] for r in results
            if r["mode"] == mode
            and r["lambda"] == 1.0
        ]

        d = [
            r[key + "_delta_pp"]
            for r in pair_results
            if r["mode"] == mode
        ]

        assert len(a) == len(b) == len(d) == 5

        if any(v is None for v in a + b + d):
            continue

        aggregate.append({
            "mode": mode,
            "metric": key,
            "n_seeds": 5,
            "lambda01_mean_pct": statistics.mean(a),
            "lambda01_sd": statistics.stdev(a),
            "lambda10_mean_pct": statistics.mean(b),
            "lambda10_sd": statistics.stdev(b),
            "paired_delta_mean_pp": statistics.mean(d),
            "paired_delta_sd": statistics.stdev(d),
        })

write_tsv(
    ROOT / "mmimdb_final_aggregate.tsv",
    aggregate
)

summary = {
    "status": "MMIMDB_FIVE_SEED_PAIRED_PASS",
    "seeds": SEEDS,
    "unique_test_movies": N_MOVIES,
    "unique_image_plot_pairs": N,
    "model_evaluations": len(results),
    "total_prediction_records": len(results) * N,
    "label_dimension": N_LABELS,
    "total_saved_logit_values":
        len(results) * N * N_LABELS,
    "pair_level_et_eligible": 10288,
    "shared_missing_table_across_seeds": True,
    "alignment_mismatches": 0,
    "complete_et_asr": "N/A",
    "max_historical_f1_difference_pp": max(
        abs(r["historical_f1_difference_pp"])
        for r in results
    ),
    "max_historical_et_difference_pp": max(
        abs(r["historical_et_difference_pp"])
        for r in results
        if r["historical_et_difference_pp"] is not None
    ),
    "max_independent_metric_difference_pp": max(
        r["max_logged_metric_difference_pp"]
        for r in results
    ),
    "aggregate": aggregate,
    "training_performed": False,
}

(ROOT / "mmimdb_final_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))
print("\n===== EVAL 014 FINAL PASS =====")
