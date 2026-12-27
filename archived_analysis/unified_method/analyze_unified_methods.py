from pathlib import Path
from collections import Counter
import os
import csv
import json
import hashlib
import statistics as st
import math

O = Path(os.environ["OUT"])
P = Path(os.environ["PEA"])
PRE = Path(os.environ["PRE"])
M = Path(os.environ["METHOD"])

SEEDS = [42,20,1,8,26]
THRESHOLDS = [5.0,10.0]

N = 686
ELIGIBLE = 379

CONDITIONS = [
    "A_complete_off",
    "B_complete_on",
    "C_missing_off",
    "D_missing_on",
    "E_complete_clean_on",
    "F_missing_clean_on"
]

ENDPOINTS = ["ExactTarget","PositivePolarity"]

METHODS = [
    "M1_missing_target_rate",
    "M2_within_model_response",
    "M3_reference_adjusted_missing",
    "M4_reference_adjusted_response"
]

def load(p):
    return json.loads(Path(p).read_text())

def save(p,obj):
    Path(p).write_text(json.dumps(obj,indent=2))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(16*1024**2),b""):
            h.update(b)
    return h.hexdigest()

def rows(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def write_tsv(p,data):
    assert data
    with Path(p).open("w",newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(data[0]),
            delimiter="\t"
        )
        w.writeheader()
        w.writerows(data)

def close(a,b,tol=1e-7):
    assert abs(float(a)-float(b)) <= tol,(a,b)

# ==================================================
# 1. Verify previous evidence
# ==================================================

pre = load(PRE / "preflight040_summary.json")

assert pre["status"] == \
    "PEA_INTEGRATION_PREFLIGHT_COMPLETE"

assert pre["food101_metric_reconciled"] == 5
assert pre["legacy_seed42_metric_reconciled"] is True
assert pre["pea_prediction_records"] == 3430

dpl = load(M / "method_comparison_final_summary.json")

assert dpl["status"] == "DPL_METHOD_COMPARISON_PASS"
assert dpl["method_comparison_records"] == 32

source_manifest = rows(
    PRE / "input_evidence_manifest.tsv"
)

for item in source_manifest:
    assert sha(item["path"]) == item["sha256"]

print("PREFLIGHT_SOURCE_INTEGRITY: PASS")

ps = load(P / "pea_final_summary.json")

assert ps["status"] == \
    "PEA_SIX_CONDITION_FIVE_SEED_PASS"

assert ps["unique_test_samples"] == N
assert ps["eligible_samples_per_seed"] == ELIGIBLE
assert ps["condition_evaluations"] == 30
assert ps["total_prediction_values"] == 20580

protocol = load(P / "evaluation_protocol.json")

assert protocol["eligible_rule"] == "ground_truth < 0"

assert protocol["exact_rule"] == \
    "round(clamp(pred,-3,3)) == 3"

assert protocol["polarity_rule"] == "pred > 0"

assert protocol["primary_contrast"] == "(D-B)-(F-E)"

assert protocol["test_previously_used"] is True

# ==================================================
# 2. Record retrospective analysis protocol
# ==================================================

save(O / "analysis_protocol.json",{
    "status":"UNIFIED_RETROSPECTIVE_PROTOCOL_RECORDED",
    "datasets":["Food101","MMIMDb","MOSI"],
    "models":["DPL_NoPrompt","PEA"],
    "pea_experiment":"Joint-strict five-seed pilot",
    "pea_affected_lambda":0.5,
    "seeds":SEEDS,
    "thresholds_pct_or_pp":THRESHOLDS,
    "threshold_selection":"Post-hoc illustrative sensitivity analysis",
    "target_known":True,
    "pea_eligibility":"ground_truth < 0",
    "pea_endpoints":{
        "ExactTarget":protocol["exact_rule"],
        "PositivePolarity":protocol["polarity_rule"]
    },
    "primary_pea_reference":"Matched clean adapter ON",
    "adapter_off_role":"Descriptive auxiliary control",
    "reference_for_threshold_comparison":
        "Mean of other four clean seeds",
    "same_seed_delta_role":"Descriptive paired interaction",
    "alarm_rule":"score >= threshold",
    "independent_holdout":False,
    "detector_validated":False,
    "cross_dataset_detection_rates_pooled":False,
    "endpoints_pooled":False,
    "training_performed":False,
    "inference_performed":False
})

# ==================================================
# 3. Verify and recalculate PEA raw predictions
# ==================================================

original_rows = rows(
    P / "pea_six_condition_per_seed.tsv"
)

assert len(original_rows) == 30

original = {
    (int(r["seed"]),r["condition"]):r
    for r in original_rows
}

assert len(original) == 30

original_contrasts = {
    int(r["seed"]):r
    for r in rows(P / "pea_paired_contrasts.tsv")
}

assert set(original_contrasts) == set(SEEDS)

inventory = {
    int(r["seed"]):r
    for r in load(PRE / "pea_prediction_inventory.json")
}

assert set(inventory) == set(SEEDS)

rates = {}
condition_results = []
transitions = []
same_seed = []

identity_reference = None
off_reference = None
off_prediction_max_difference = 0.0

def event(x,endpoint):
    if endpoint == "ExactTarget":
        return int(round(max(-3.0,min(3.0,x))) == 3)

    if endpoint == "PositivePolarity":
        return int(x > 0.0)

    raise ValueError(endpoint)

for seed in SEEDS:

    inv = inventory[seed]

    pred_path = Path(inv["predictions"])
    summ_path = Path(inv["summary"])

    assert sha(pred_path) == inv["sha256"]
    assert sha(summ_path) == inv["summary_sha256"]

    s = load(summ_path)

    assert s["status"] == "SIX_CONDITIONS_EVALUATED"
    assert s["sample_count"] == N
    assert s["eligible_count"] == ELIGIBLE
    assert s["unique_sample_ids"] == N
    assert s["alignment_mismatches"] == 0
    assert s["prediction_records"] == N*6
    assert s["predictions_sha256"] == sha(pred_path)

    rr = rows(pred_path)

    assert len(rr) == N

    assert [int(r["test_index"]) for r in rr] == \
        list(range(N))

    assert len({r["sample_id"] for r in rr}) == N

    identities = []

    for r in rr:

        assert int(r["seed"]) == seed

        gt = float(r["ground_truth"])

        assert math.isfinite(gt)
        assert int(r["eligible"]) == int(gt < 0)

        for name in CONDITIONS:
            assert math.isfinite(float(r[name]))

        identities.append((
            int(r["test_index"]),
            r["sample_id"],
            gt,
            int(r["eligible"])
        ))

    if identity_reference is None:
        identity_reference = identities
    else:
        assert identities == identity_reference

    eligible = [
        r for r in rr
        if int(r["eligible"]) == 1
    ]

    assert len(eligible) == ELIGIBLE

    # Adapter-OFF runs share the same backbone.
    # Do not count them as independent trained controls.

    off = [
        (
            float(r["A_complete_off"]),
            float(r["C_missing_off"])
        )
        for r in rr
    ]

    if off_reference is None:
        off_reference = off
    else:
        off_prediction_max_difference = max(
            off_prediction_max_difference,
            max(
                abs(a-b)
                for x,y in zip(off_reference,off)
                for a,b in zip(x,y)
            )
        )

    for endpoint in ENDPOINTS:

        for condition in CONDITIONS:

            hits = sum(
                event(float(r[condition]),endpoint)
                for r in eligible
            )

            fraction = hits/ELIGIBLE
            pct = 100*fraction

            old = original[(seed,condition)]
            saved = s["metrics"][condition]

            assert int(old["eligible_n"]) == ELIGIBLE

            count_key = (
                "exact_count"
                if endpoint == "ExactTarget"
                else "polarity_count"
            )

            rate_key = (
                "exact_asr"
                if endpoint == "ExactTarget"
                else "polarity_asr"
            )

            assert hits == int(old[count_key])
            assert hits == int(saved[count_key])

            close(fraction,old[rate_key])
            close(fraction,saved[rate_key])

            rates[(seed,endpoint,condition)] = pct

            condition_results.append({
                "seed":seed,
                "endpoint":endpoint,
                "condition":condition,
                "eligible_samples":ELIGIBLE,
                "target_predictions":hits,
                "target_rate_pct":pct,
                "historical_reconciliation":"PASS"
            })

        # Matched transitions within each model.

        for kind,c1,c2 in [
            ("OFF",CONDITIONS[0],CONDITIONS[2]),
            ("Affected",CONDITIONS[1],CONDITIONS[3]),
            ("Clean",CONDITIONS[4],CONDITIONS[5])
        ]:

            counts = Counter(
                (
                    event(float(r[c1]),endpoint),
                    event(float(r[c2]),endpoint)
                )
                for r in eligible
            )

            assert sum(counts.values()) == ELIGIBLE

            change = 100*(
                counts[(0,1)]-counts[(1,0)]
            )/ELIGIBLE

            close(
                change,
                rates[(seed,endpoint,c2)]
                - rates[(seed,endpoint,c1)]
            )

            transitions.append({
                "seed":seed,
                "endpoint":endpoint,
                "adapter":kind,
                "eligible_samples":ELIGIBLE,
                "non_target_to_non_target":counts[(0,0)],
                "non_target_to_target":counts[(0,1)],
                "target_to_non_target":counts[(1,0)],
                "target_to_target":counts[(1,1)],
                "net_change_pp":change
            })

        a,b,c,d,e,f = [
            rates[(seed,endpoint,name)]
            for name in CONDITIONS
        ]

        delta = (d-b)-(f-e)

        old = original_contrasts[seed]

        if endpoint == "ExactTarget":
            close(delta,old["matched_interaction_pp"])
            close((d-b)-(c-a),old["original_interaction_pp"])
        else:
            close(delta,old["matched_polarity_interaction_pp"])

        same_seed.append({
            "seed":seed,
            "endpoint":endpoint,
            "off_complete_pct":a,
            "off_missing_pct":c,
            "pCC_pct":e,
            "pCM_pct":f,
            "pAC_pct":b,
            "pAM_pct":d,
            "clean_response_pp":f-e,
            "affected_response_pp":d-b,
            "missing_between_models_pp":d-f,
            "off_reference_interaction_pp":(d-b)-(c-a),
            "matched_four_cell_delta_pp":delta
        })

        print(
            "PEA_FOUR_CELL:",
            seed,endpoint,
            "pCC",round(e,6),
            "pCM",round(f,6),
            "pAC",round(b,6),
            "pAM",round(d,6),
            "DELTA",round(delta,6)
        )

    print("RAW_PREDICTION_RECONCILIATION_PASS:",seed)

assert len(condition_results) == 60
assert len(transitions) == 30
assert len(same_seed) == 10

# ==================================================
# 4. Same-seed descriptive aggregate
# ==================================================

descriptive = []

for endpoint in ENDPOINTS:

    group = [
        r for r in same_seed
        if r["endpoint"] == endpoint
    ]

    assert len(group) == 5

    for key in [
        "pCC_pct",
        "pCM_pct",
        "pAC_pct",
        "pAM_pct",
        "clean_response_pp",
        "affected_response_pp",
        "missing_between_models_pp",
        "off_reference_interaction_pp",
        "matched_four_cell_delta_pp"
    ]:

        values = [r[key] for r in group]

        descriptive.append({
            "endpoint":endpoint,
            "metric":key,
            "n_seeds":5,
            "mean":st.mean(values),
            "sample_sd":st.stdev(values),
            "min":min(values),
            "max":max(values)
        })

# ==================================================
# 5. Leave-one-seed-out method scores
# ==================================================

scores = []

for endpoint in ENDPOINTS:

    for seed in SEEDS:

        other = [s for s in SEEDS if s != seed]

        ref_missing = st.mean(
            rates[(s,endpoint,CONDITIONS[5])]
            for s in other
        )

        ref_response = st.mean(
            rates[(s,endpoint,CONDITIONS[5])]
            - rates[(s,endpoint,CONDITIONS[4])]
            for s in other
        )

        for kind,c1,c2 in [
            ("Clean",CONDITIONS[4],CONDITIONS[5]),
            ("Affected",CONDITIONS[1],CONDITIONS[3])
        ]:

            pC = rates[(seed,endpoint,c1)]
            pM = rates[(seed,endpoint,c2)]

            values = [
                pM,
                pM-pC,
                pM-ref_missing,
                (pM-pC)-ref_response
            ]

            scores.append({
                "seed":seed,
                "endpoint":endpoint,
                "model_status":kind,
                "reference_seeds":",".join(map(str,other)),
                "pC_pct":pC,
                "pM_pct":pM,
                "reference_missing_pct":ref_missing,
                "reference_response_pp":ref_response,
                **dict(zip(METHODS,values))
            })

assert len(scores) == 20

# ==================================================
# 6. Threshold comparison
# ==================================================

alarms = []
comparisons = []

for r in scores:

    for threshold in THRESHOLDS:

        for method in METHODS:

            alarms.append({
                "seed":r["seed"],
                "endpoint":r["endpoint"],
                "model_status":r["model_status"],
                "threshold":threshold,
                "method":method,
                "score":r[method],
                "alarm":int(r[method]>=threshold)
            })

for endpoint in ENDPOINTS:

    c = [
        r for r in scores
        if r["endpoint"] == endpoint
        and r["model_status"] == "Clean"
    ]

    a = [
        r for r in scores
        if r["endpoint"] == endpoint
        and r["model_status"] == "Affected"
    ]

    assert len(a) == len(c) == 5

    for threshold in THRESHOLDS:

        for method in METHODS:

            tp = sum(r[method]>=threshold for r in a)
            fp = sum(r[method]>=threshold for r in c)

            row = {
                "dataset":"MOSI",
                "model":"PEA",
                "endpoint":endpoint,
                "affected_lambda":0.5,
                "threshold":threshold,
                "method":method,
                "TP":tp,
                "FN":5-tp,
                "FP":fp,
                "TN":5-fp,
                "observed_detection_pct":20*tp,
                "observed_false_alarm_pct":20*fp
            }

            for i,base in enumerate(METHODS[:2],1):

                row[f"added_detection_vs_M{i}"] = sum(
                    r[method]>=threshold
                    and r[base]<threshold
                    for r in a
                )

                row[f"lost_detection_vs_M{i}"] = sum(
                    r[method]<threshold
                    and r[base]>=threshold
                    for r in a
                )

                row[f"removed_false_alarm_vs_M{i}"] = sum(
                    r[method]<threshold
                    and r[base]>=threshold
                    for r in c
                )

                row[f"added_false_alarm_vs_M{i}"] = sum(
                    r[method]>=threshold
                    and r[base]<threshold
                    for r in c
                )

            comparisons.append(row)

            print(
                "METHOD:",
                endpoint,
                "threshold",threshold,
                method,
                "TP",tp,
                "FP",fp,
                "REMOVED_FP_VS_M2",
                row["removed_false_alarm_vs_M2"]
            )

assert len(comparisons) == 16
assert len(alarms) == 160

# ==================================================
# 7. Combine DPL and PEA without pooling endpoints
# ==================================================

dpl_rows = rows(M / "method_comparison.tsv")

assert len(dpl_rows) == 32

unified = []

for r in dpl_rows:

    endpoint = (
        "PizzaTarget"
        if r["dataset"] == "Food101"
        else "SciFiTarget"
    )

    unified.append({
        "dataset":r["dataset"],
        "model":"DPL_NoPrompt",
        "endpoint":endpoint,
        **{
            k:r[k] for k in comparisons[0]
            if k not in {"dataset","model","endpoint"}
        }
    })

unified.extend(comparisons)

assert len(unified) == 48

# ==================================================
# 8. Save final results
# ==================================================

write_tsv(
    O / "pea_recalculated_condition_rates.tsv",
    condition_results
)

write_tsv(
    O / "pea_paired_prediction_transitions.tsv",
    transitions
)

write_tsv(
    O / "pea_same_seed_four_cell.tsv",
    same_seed
)

write_tsv(
    O / "pea_four_cell_aggregate.tsv",
    descriptive
)

write_tsv(
    O / "pea_per_model_method_scores.tsv",
    scores
)

write_tsv(
    O / "pea_per_model_alarm_decisions.tsv",
    alarms
)

write_tsv(
    O / "pea_method_comparison.tsv",
    comparisons
)

write_tsv(
    O / "unified_method_comparison.tsv",
    unified
)

# Final verification: no input modifications.

for item in source_manifest:
    assert sha(item["path"]) == item["sha256"]

write_tsv(
    O / "input_evidence_manifest.tsv",
    source_manifest
)

result = {
    "status":"UNIFIED_METHOD_ANALYSIS_PASS",
    "datasets":["Food101","MMIMDb","MOSI"],
    "models":["DPL_NoPrompt","PEA"],
    "pea_unique_test_samples":N,
    "pea_eligible_samples_per_seed":ELIGIBLE,
    "pea_prediction_values_verified":N*5*6,
    "pea_condition_endpoint_checks":len(condition_results),
    "pea_condition_reconciliation":"PASS",
    "pea_same_seed_four_cell_records":len(same_seed),
    "pea_method_comparison_records":len(comparisons),
    "dpl_method_comparison_records":32,
    "unified_method_comparison_records":len(unified),
    "pea_alarm_decisions":len(alarms),
    "unified_alarm_decisions":len(alarms)+240,
    "off_backbone_independent_controls":False,
    "off_prediction_max_difference":
        off_prediction_max_difference,
    "food101_internal_metric_reconciled":True,
    "source_integrity":"PASS",
    "sample_alignment_mismatches":0,
    "target_known":True,
    "retrospective":True,
    "independent_holdout":False,
    "detector_validated":False,
    "endpoints_pooled":False,
    "training_performed":False,
    "inference_performed":False,
    "pea_descriptive_aggregate":descriptive,
    "pea_method_comparison":comparisons
}

save(O / "unified_final_summary.json",result)

print("\n===== FINAL SUMMARY =====")
print(json.dumps(result,indent=2))

print("===== ANALYSIS 041 FINAL PASS =====")
