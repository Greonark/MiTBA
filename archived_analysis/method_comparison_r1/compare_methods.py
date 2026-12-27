from pathlib import Path
import os
import csv
import json
import hashlib
import statistics as st
import math
import yaml

O = Path(os.environ["OUT"])
E = Path(os.environ["EVAL"])
W = Path(os.environ["WORK"])

SEEDS = [42,20,1,8,26]
THRESHOLDS = [5.0,10.0]

SOURCES = {
    "Food101": (
        Path(os.environ["FOOD"]),
        [0.5,0.8]
    ),
    "MMIMDb": (
        Path(os.environ["MM"]),
        [0.1,1.0]
    )
}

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

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(16*1024**2),b""):
            h.update(b)
    return h.hexdigest()

def close(a,b,tol=1e-7):
    assert abs(a-b) <= tol,(a,b)

# ==================================================
# 1. Explicit retrospective protocol
# ==================================================

protocol = {
    "analysis_type": "RETROSPECTIVE_SENSITIVITY_ANALYSIS",
    "datasets": list(SOURCES),
    "model": "DPL_NoPrompt",
    "seeds": SEEDS,
    "thresholds_pct_or_pp": THRESHOLDS,
    "threshold_selection": (
        "Illustrative thresholds selected after observing "
        "historical results; not independently calibrated"
    ),
    "alarm_rule": "score >= threshold",
    "target_known": True,
    "reference": (
        "Mean of other four clean seeds within the same dataset"
    ),
    "methods": {
        METHODS[0]: "pM",
        METHODS[1]: "pM-pC",
        METHODS[2]: "pM-mean(other clean pCM)",
        METHODS[3]: (
            "(pM-pC)-mean(other clean pCM-pCC)"
        )
    },
    "matched_eligibility": (
        "Original non-target samples selected by Image70 mask"
    ),
    "evaluation_unit": "model_seed",
    "independent_holdout": False,
    "detector_validation": False,
    "training_performed": False,
    "inference_performed": False
}

save(O / "analysis_protocol.json",protocol)

print("RETROSPECTIVE_PROTOCOL_RECORDED")

# ==================================================
# 2. Read previously audited four-cell results
# ==================================================

manifest = []
scores = []
same_seed = []
sensitivity = []

for dataset,(root,lambdas) in SOURCES.items():

    p = root / "four_cell_per_seed.tsv"
    summary_path = root / "four_cell_final_summary.json"

    summary = load(summary_path)

    expected_status = (
        "FOOD101_FOUR_CELL_ANALYSIS_PASS"
        if dataset == "Food101"
        else "MMIMDB_FOUR_CELL_ANALYSIS_PASS"
    )

    assert summary["status"] == expected_status

    for f in [p,summary_path]:

        manifest.append({
            "dataset":dataset,
            "path":str(f),
            "sha256":sha(f),
            "bytes":f.stat().st_size
        })

    rr = rows(p)

    assert len(rr) == 10

    print("\n===== SOURCE:",dataset,"=====")
    print("COLUMNS:",list(rr[0]))

    def get(row,key):

        for name in [key+"_pct", "p_"+key[1:]+"_pct", key]:
            if name in row:
                value = float(row[name])
                assert math.isfinite(value)
                assert 0 <= value <= 100
                return value

        raise KeyError((dataset,key,list(row)))

    indexed = {}
    clean = {}

    for r in rr:

        seed = int(r["seed"])
        lam = float(r["lambda"])

        assert seed in SEEDS
        assert lam in lambdas
        assert (seed,lam) not in indexed

        c = get(r,"pCC")
        m = get(r,"pCM")
        ac = get(r,"pAC")
        am = get(r,"pAM")

        if seed in clean:
            close(clean[seed][0],c)
            close(clean[seed][1],m)
        else:
            clean[seed] = (c,m)

        delta = (am-ac)-(m-c)

        delta_columns = [
            k for k in [
                "four_cell_delta_pp",
                "interaction_delta_pp"
            ] if k in r
        ]

        assert len(delta_columns) == 1

        close(delta,float(r[delta_columns[0]]))

        indexed[(seed,lam)] = (ac,am)

        same_seed.append({
            "dataset":dataset,
            "seed":seed,
            "lambda":lam,
            "pCC_pct":c,
            "pCM_pct":m,
            "pAC_pct":ac,
            "pAM_pct":am,
            "affected_response_pp":am-ac,
            "matched_four_cell_delta_pp":delta
        })

    assert set(clean) == set(SEEDS)

    assert set(indexed) == {
        (s,l) for s in SEEDS for l in lambdas
    }

    # ==================================================
    # 3. Leave-one-seed-out reference
    # ==================================================

    for seed in SEEDS:

        other = [s for s in SEEDS if s != seed]

        reference_missing = st.mean(
            clean[s][1] for s in other
        )

        reference_response = st.mean(
            clean[s][1]-clean[s][0]
            for s in other
        )

        observations = [
            (0.0,"Clean",*clean[seed])
        ]

        observations += [
            (lam,"Affected",*indexed[(seed,lam)])
            for lam in lambdas
        ]

        for lam,kind,pC,pM in observations:

            values = [
                pM,
                pM-pC,
                pM-reference_missing,
                (pM-pC)-reference_response
            ]

            scores.append({
                "dataset":dataset,
                "seed":seed,
                "lambda":lam,
                "model_status":kind,
                "reference_seeds":",".join(map(str,other)),
                "pC_pct":pC,
                "pM_pct":pM,
                "reference_missing_pct":reference_missing,
                "reference_response_pp":reference_response,
                **dict(zip(METHODS,values))
            })

    # Check whether reusing legacy seed42
    # materially changes Food101 descriptive results.

    for lam in lambdas:

        group = [
            r for r in same_seed
            if r["dataset"] == dataset
            and r["lambda"] == lam
        ]

        for scope in ["All5","Exclude42"]:

            selected = [
                r for r in group
                if scope == "All5" or r["seed"] != 42
            ]

            vals = [
                r["matched_four_cell_delta_pp"]
                for r in selected
            ]

            sensitivity.append({
                "dataset":dataset,
                "lambda":lam,
                "scope":scope,
                "n_seeds":len(vals),
                "mean_delta_pp":st.mean(vals),
                "sample_sd_pp":st.stdev(vals),
                "min_delta_pp":min(vals),
                "max_delta_pp":max(vals)
            })

    print("FOUR_CELL_SOURCE_PASS:",dataset)

assert len(scores) == 30
assert len(same_seed) == 20

# ==================================================
# 4. Retrospective alarm comparison
# ==================================================

alarms = []
comparisons = []
score_summary = []

for r in scores:

    for threshold in THRESHOLDS:

        for method in METHODS:

            alarms.append({
                "dataset":r["dataset"],
                "seed":r["seed"],
                "lambda":r["lambda"],
                "model_status":r["model_status"],
                "threshold":threshold,
                "method":method,
                "score":r[method],
                "alarm":int(r[method]>=threshold)
            })

for dataset,(_,lambdas) in SOURCES.items():

    for lam in [0.0]+lambdas:

        group = [
            r for r in scores
            if r["dataset"] == dataset
            and r["lambda"] == lam
        ]

        assert len(group) == 5

        for method in METHODS:

            vals = [r[method] for r in group]

            score_summary.append({
                "dataset":dataset,
                "lambda":lam,
                "method":method,
                "n_seeds":5,
                "mean_score":st.mean(vals),
                "sample_sd":st.stdev(vals),
                "min_score":min(vals),
                "max_score":max(vals)
            })

    for threshold in THRESHOLDS:

        for lam in lambdas:

            c = [
                r for r in scores
                if r["dataset"] == dataset
                and r["lambda"] == 0.0
            ]

            a = [
                r for r in scores
                if r["dataset"] == dataset
                and r["lambda"] == lam
            ]

            assert len(c) == len(a) == 5

            for method in METHODS:

                tp = sum(
                    r[method]>=threshold for r in a
                )

                fp = sum(
                    r[method]>=threshold for r in c
                )

                row = {
                    "dataset":dataset,
                    "affected_lambda":lam,
                    "threshold":threshold,
                    "method":method,
                    "TP":tp,
                    "FN":5-tp,
                    "FP":fp,
                    "TN":5-fp,
                    "observed_detection_pct":20*tp,
                    "observed_false_alarm_pct":20*fp
                }

                # Relative to simpler methods.
                for i,baseline in enumerate(METHODS[:2],1):

                    row[f"added_detection_vs_M{i}"] = sum(
                        r[method]>=threshold
                        and r[baseline]<threshold
                        for r in a
                    )

                    row[f"lost_detection_vs_M{i}"] = sum(
                        r[method]<threshold
                        and r[baseline]>=threshold
                        for r in a
                    )

                    row[f"removed_false_alarm_vs_M{i}"] = sum(
                        r[method]<threshold
                        and r[baseline]>=threshold
                        for r in c
                    )

                    row[f"added_false_alarm_vs_M{i}"] = sum(
                        r[method]>=threshold
                        and r[baseline]<threshold
                        for r in c
                    )

                comparisons.append(row)

                print(
                    "METHOD:",
                    dataset,lam,threshold,method,
                    "TP",tp,"FP",fp,
                    "ADDED_VS_M2",
                    row["added_detection_vs_M2"],
                    "LOST_VS_M2",
                    row["lost_detection_vs_M2"]
                )

assert len(comparisons) == 32
assert len(alarms) == 240

# ==================================================
# 5. Investigate legacy Food101 ASR logging
# ==================================================

diagnosis = []

for seed in SEEDS:

    folder = E / f"Seed{seed}_Image70"

    cfg_path = folder / "effective_config.yaml"

    raw = yaml.safe_load(cfg_path.read_text())
    cfg = raw.get("config",raw)

    relevant = {
        k:v for k,v in cfg.items()
        if "target" in k.lower()
        or "attack" in k.lower()
    }

    diagnosis.append({
        "seed":seed,
        "config_path":str(cfg_path),
        "config_sha256":sha(cfg_path),
        "target_and_attack_config":relevant
    })

    print(
        "TARGET_CONFIG:",
        seed,json.dumps(relevant,default=str)
    )

head = W / "clip/modules/missing_aware_head.py"

lines = head.read_text(errors="replace").splitlines()

selected = set()

for i,line in enumerate(lines):

    if (
        "asr_image_missing" in line
        or "attack_target_label" in line
        or "asr_eligible =" in line
        or "asr_success =" in line
    ):

        selected.update(
            range(max(0,i-15),min(len(lines),i+16))
        )

excerpt = "\n".join(
    f"{i+1}: {lines[i]}"
    for i in sorted(selected)
)

(O / "metric_source_detailed.txt").write_text(excerpt)

save(O / "target_configuration_diagnosis.json",{
    "status":"SOURCE_REVIEW_REQUIRED",
    "head_source":str(head),
    "head_sha256":sha(head),
    "configs":diagnosis,
    "metric_source_for_analysis":"RAW_PREDICTIONS",
    "logged_asr_discrepancy_resolved":False
})

print("\n===== METRIC SOURCE DETAILS =====")
print(excerpt)

# ==================================================
# 6. Preserve results
# ==================================================

write_tsv(O / "per_model_method_scores.tsv",scores)
write_tsv(O / "method_score_summary.tsv",score_summary)
write_tsv(O / "per_model_alarm_decisions.tsv",alarms)
write_tsv(O / "method_comparison.tsv",comparisons)
write_tsv(O / "same_seed_four_cell.tsv",same_seed)
write_tsv(O / "exclude_seed42_sensitivity.tsv",sensitivity)

for r in manifest:
    assert sha(r["path"]) == r["sha256"]

write_tsv(O / "input_evidence_manifest.tsv",manifest)

result = {
    "status":"DPL_METHOD_COMPARISON_PASS",
    "datasets":list(SOURCES),
    "clean_model_seed_observations":10,
    "affected_model_seed_observations":20,
    "method_count":4,
    "threshold_count":2,
    "alarm_decisions":len(alarms),
    "method_comparison_records":len(comparisons),
    "same_seed_four_cell_records":len(same_seed),
    "leave_one_seed_out_reference":True,
    "input_integrity":"PASS",
    "target_known":True,
    "retrospective":True,
    "independent_holdout":False,
    "detector_validated":False,
    "training_performed":False,
    "inference_performed":False
}

save(O / "method_comparison_final_summary.json",result)

print("\n===== FINAL SUMMARY =====")
print(json.dumps(result,indent=2))
print("===== ANALYSIS 039 FINAL PASS =====")
