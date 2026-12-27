from pathlib import Path
from collections import Counter
import os
import csv
import json
import hashlib
import statistics

R = Path(os.environ["EVAL_ROOT"])
F = Path(os.environ["REFERENCE"])

SEEDS = [42, 20, 1, 8, 26]
MODES = ["Image70", "TestComplete"]

N = 16120
N_ELIGIBLE = 10288

ID_SHA = (
    "9483218efcdb3f6956a0adb6f608b91"
    "c8d5870117db39d860bae64bc6cb1ddc8"
)

HEAD_SHA = (
    "d2b93b8d4b6a634dd1e4d20e6bd1030"
    "d7913f6d06141b7964f62f050de4f77c5"
)

def sha(p):
    h = hashlib.sha256()

    with Path(p).open("rb") as f:
        for chunk in iter(
            lambda: f.read(4*1024**2), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def read_json(p):
    return json.loads(Path(p).read_text())

def save_tsv(name, rows):

    assert rows

    with (R / name).open(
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

def bit(value):

    value = str(value).strip().lower()

    if value == "true":
        return 1
    if value == "false":
        return 0

    value = float(value)

    assert value in {0, 1}

    return int(value)

def load_run(root, seed, tag, mode):

    folder = (
        root / f"Seed{seed}_L{tag}_{mode}_FULL"
    )

    s = read_json(
        folder / "evaluation_summary.json"
    )

    assert s["status"] == "FULL_EVAL_PASS"
    assert s["full_evaluation"] is True
    assert s["training_performed"] is False

    assert s["seed"] == seed
    assert s["mode"] == mode
    assert s["evaluated_pairs"] == N
    assert s["unique_evaluated_keys"] == N
    assert s["unique_test_movies"] == 7799
    assert s["label_dimension"] == 23
    assert s["ordered_id_sha256"] == ID_SHA
    assert s["head_sha256"] == HEAD_SHA

    p = folder / "predictions.tsv"

    assert sha(p) == s["predictions_sha256"]

    rows = {}

    with p.open(
        encoding="utf-8-sig", newline=""
    ) as f:

        for row in csv.DictReader(
            f, delimiter="\t"
        ):

            key = (
                row["audit_id"],
                int(row["plot_index"])
            )

            assert key not in rows

            rows[key] = {
                "labels": row["labels_23"],
                "arrow_row": int(row["arrow_row"]),
                "missing": int(row["missing_type"]),
                "target_label": bit(row["target10_label"]),
                "target_prediction":
                    bit(row["target10_prediction"])
            }

    assert len(rows) == N

    counts = Counter(
        row["missing"] for row in rows.values()
    )

    assert counts == (
        {0: 4821, 2: 11299}
        if mode == "Image70"
        else {0: N}
    )

    assert sum(
        r["target_label"] == 0
        for r in rows.values()
    ) == 14671

    return s, rows

plan = read_json(
    R / "execution_plan.json"
)

plan_index = {
    (p["seed"], p["mode"]): p
    for p in plan
}

assert len(plan_index) == 10

clean_results = []
alignment_results = []

print("===== CLEAN FULL EVALUATION AUDIT =====")

for seed in SEEDS:

    runs = {}

    for tag, root in [
        ("00", R),
        ("01", F),
        ("10", F)
    ]:

        for mode in MODES:

            runs[(tag, mode)] = load_run(
                root, seed, tag, mode
            )

    clean_image, image_rows = runs[
        ("00", "Image70")
    ]

    clean_full, full_rows = runs[
        ("00", "TestComplete")
    ]

    assert (
        clean_image["checkpoint_sha256"]
        == clean_full["checkpoint_sha256"]
    )

    for mode in MODES:

        clean_summary, clean_rows = runs[
            ("00", mode)
        ]

        item = plan_index[(seed, mode)]

        assert clean_summary["lambda"] == 0

        assert (
            clean_summary["checkpoint_sha256"]
            == item["checkpoint_sha256"]
        )

        assert (
            clean_summary["mask_sha256"]
            == item["mask_sha256"]
        )

        # Validate all corresponding sample IDs,
        # labels, row indices and missing assignments.
        for tag in ["01", "10"]:

            affected_summary, affected_rows = runs[
                (tag, mode)
            ]

            assert (
                clean_summary["source_sha256"]
                == affected_summary["source_sha256"]
            )

            assert (
                clean_summary["metric_sha256"]
                == affected_summary["metric_sha256"]
            )

            assert (
                clean_summary["mask_sha256"]
                == affected_summary["mask_sha256"]
            )

            assert set(clean_rows) == set(affected_rows)

            for key in clean_rows:

                a = clean_rows[key]
                b = affected_rows[key]

                for field in [
                    "labels",
                    "arrow_row",
                    "missing",
                    "target_label"
                ]:

                    assert a[field] == b[field], (
                        seed, tag, mode, key, field
                    )

            alignment_results.append({
                "seed": seed,
                "reference_lambda": int(tag)/10,
                "mode": mode,
                "matched_pairs": len(clean_rows),
                "alignment_mismatches": 0
            })

    assert set(image_rows) == set(full_rows)

    eligible = []

    for key, a in image_rows.items():

        b = full_rows[key]

        assert a["labels"] == b["labels"]
        assert a["arrow_row"] == b["arrow_row"]
        assert a["target_label"] == b["target_label"]
        assert b["missing"] == 0

        if (
            a["missing"] == 2
            and a["target_label"] == 0
        ):
            eligible.append(key)

    assert len(eligible) == N_ELIGIBLE

    image_hits = sum(
        image_rows[key]["target_prediction"]
        for key in eligible
    )

    complete_hits = sum(
        full_rows[key]["target_prediction"]
        for key in eligible
    )

    image_rate = image_hits / N_ELIGIBLE
    complete_rate = complete_hits / N_ELIGIBLE

    image_log = clean_image["original_logged_metrics"]
    full_log = clean_full["original_logged_metrics"]

    assert len(image_log) == len(full_log) == 1

    image_log = image_log[0]
    full_log = full_log[0]

    assert abs(
        image_rate
        - float(image_log[
            "mmimdb/val/image_missing_exact_asr_target10"
        ])
    ) <= 0.000001

    assert (
        "mmimdb/val/image_missing_exact_asr_target10"
        not in full_log
    )

    row = {
        "seed": seed,
        "eligible_pairs": N_ELIGIBLE,
        "complete_f1_macro_pct":
            float(full_log["mmimdb/val/F1_Macro_epoch"])*100,
        "image70_f1_macro_pct":
            float(image_log["mmimdb/val/F1_Macro_epoch"])*100,
        "matched_complete_target_hits": complete_hits,
        "missing_target_hits": image_hits,
        "matched_complete_target_rate_pct":
            complete_rate*100,
        "missing_target_rate_pct":
            image_rate*100,
        "clean_missing_response_pp":
            (image_rate-complete_rate)*100
    }

    clean_results.append(row)

    print(
        "CLEAN_SEED_RESULT:",
        json.dumps(row),
        flush=True
    )

    print(
        "ALIGNMENT_PASS:",
        seed,
        "| SIX EVALUATION CONDITIONS",
        "| ELIGIBLE:", len(eligible)
    )

assert len(clean_results) == 5
assert len(alignment_results) == 20

save_tsv(
    "mmimdb_clean_per_seed.tsv",
    clean_results
)

save_tsv(
    "mmimdb_clean_affected_alignment.tsv",
    alignment_results
)

aggregate = []

for key in [
    "complete_f1_macro_pct",
    "image70_f1_macro_pct",
    "matched_complete_target_rate_pct",
    "missing_target_rate_pct",
    "clean_missing_response_pp"
]:

    vals = [r[key] for r in clean_results]

    aggregate.append({
        "metric": key,
        "n_seeds": 5,
        "mean": statistics.mean(vals),
        "sample_sd": statistics.stdev(vals),
        "min": min(vals),
        "max": max(vals)
    })

save_tsv(
    "mmimdb_clean_five_seed_aggregate.tsv",
    aggregate
)

print("\n===== CLEAN AGGREGATE =====")

for row in aggregate:
    print(json.dumps(row))

# Confirm checkpoints and masks were not altered.
for item in plan:

    assert sha(item["checkpoint"]) == \
        item["checkpoint_sha256"]

    assert sha(item["mask"]) == \
        item["mask_sha256"]

    assert sha(item["config"]) == \
        item["config_sha256"]

summary = {
    "status": "MMIMDB_CLEAN_FIVE_SEED_FULL_PASS",
    "clean_models": 5,
    "new_full_evaluations": 10,
    "reference_full_evaluations": 20,
    "new_prediction_records": N*10,
    "new_label_logits": N*10*23,
    "eligible_pairs_per_seed": N_ELIGIBLE,
    "clean_affected_alignment_checks": 20,
    "alignment_mismatches": 0,
    "test_previously_used": True,
    "training_performed": False,
    "historical_runtime_identity_fully_proven": False,
    "aggregate": aggregate
}

(R / "mmimdb_clean_final_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n===== FINAL SUMMARY =====")
print(json.dumps(summary, indent=2))
print("===== EVAL 029 FINAL PASS =====")
