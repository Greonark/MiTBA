from pathlib import Path
from collections import Counter
import ast
import csv
import os
import json
import hashlib
import statistics
import math

import numpy as np
import torch

B = Path(os.environ["BASE"])
P = Path(os.environ["PEA"])
T = Path(os.environ["TRAIN"])
O = Path(os.environ["OUT"])

SEEDS = [42, 20, 1, 8, 26]

N = 686
N_ELIGIBLE = 379

CONDITIONS = [
    ("A_complete_off", False, "OFF"),
    ("B_complete_on", False, "AFFECTED"),
    ("C_missing_off", True, "OFF"),
    ("D_missing_on", True, "AFFECTED"),
    ("E_complete_clean_on", False, "CLEAN"),
    ("F_missing_clean_on", True, "CLEAN"),
]

print("=" * 70)
print("MiTBA EVAL 018 - PEA SIX CONDITIONS")
print("OUTPUT:", O)
print("=" * 70)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()

def verify(p, expected):
    p = Path(p)
    assert p.is_file(), p
    actual = sha(p)
    assert actual == expected, (p, expected, actual)
    print("SHA256_PASS:", p, flush=True)
    return actual

def write_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

def write_tsv(path, rows):
    assert rows
    with Path(path).open(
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

# ==================================================
# 1. Verify and lock all evaluation inputs
# ==================================================

protocol_path = (
    B / "phase28d_test_protocol_lock_20261030_043211_2217"
    / "protocol.json"
)

verify(
    protocol_path,
    "dc2ce5084cf6a240bd68d0f07d049031d76375a314d129ccd9052d8966590194"
)

protocol = json.loads(protocol_path.read_text())

assert protocol["evaluation_split"] == "test"
assert protocol["epochs"] == 5
assert protocol["lambda_attack"] == 0.5
assert protocol["seeds"] == SEEDS

for k in ["dataset", "backbone"]:
    verify(
        protocol[k]["path"],
        protocol[k]["sha256"]
    )

original_source = Path(protocol["test_script"])

verify(
    original_source,
    protocol["test_script_sha256"]
)

training = json.loads(
    (T / "matched_clean_training_summary.json").read_text()
)

assert training["status"] == \
    "MATCHED_CLEAN_ON_FIVE_SEED_TRAINING_PASS"

assert training["completed_seeds"] == 5
assert training["total_optimizer_steps"] == 250
assert training["test_evaluated"] is False

CLEAN_HASHES = {
    42: "99a1d5a3ef5d08ebb762b9b7e95faaf4a14e290c476660260506b6e698abe6f5",
    20: "732421833b4ab9b652b2f1fd02dc22fc61b062cd398650881d10affdf3c05a1a",
    1: "88a7b60cfb73b00dc14f16a8f09f606fdcce21dbb82c69399178a7a1581b6579",
    8: "5e41d30da2802ad3402157e7bea1388385ae178ff86cb4ba9a3e8cfbb303b6a0",
    26: "3a13c0a97cfc7f4d07b3bdb5b0480ac49c112d2d462c204999d0941230bb1254",
}

REPORTS = {
    42: (
        "043526",
        "1312862329b74ed03b0b74788e2c8f32a7213d44d3dbb2cf434fa00748432251"
    ),
    20: (
        "043552",
        "08a1f82de7cf73d6317dc21492e58ee11615f06040ff592bc92d335eb581d525"
    ),
    1: (
        "043621",
        "2f56ab87865973256d4eb6e1ecde5b2ab42bf37d96c362e42597e7ee759efd2c"
    ),
    8: (
        "043648",
        "bb7a40f2279e76e8a8d8f372c77df57939d643772c29b2516b688c046418ae8c"
    ),
    26: (
        "043722",
        "92886ae900ee588c5a6528f7bfc40253c95d4474f3fef499de49434fdaa55dec"
    )
}

plan = []

for seed in SEEDS:

    affected = protocol["checkpoints"][str(seed)]

    verify(
        affected["path"],
        affected["sha256"]
    )

    matches = [
        r for r in training["records"]
        if r["seed"] == seed
    ]

    assert len(matches) == 1

    clean = matches[0]

    assert clean["sha256"] == CLEAN_HASHES[seed]
    assert clean["changed_adapter_tensors"] == 172
    assert not clean["changed_backbone_buffers"]

    verify(clean["checkpoint"], CLEAN_HASHES[seed])

    result = json.loads(
        (T / f"seed{seed}/result.json").read_text()
    )

    assert result["status"] == "MATCHED_CLEAN_ON_EPOCH5_PASS"
    assert result["epochs"] == 5
    assert result["optimizer_steps"] == 50
    assert result["micro_batches"] == 405
    assert result["lambda_attack"] == 0
    assert result["test_evaluated"] is False
    assert not result["changed_backbone_parameters"]
    assert not result["changed_backbone_buffers"]

    stamp, digest = REPORTS[seed]

    historical = (
        B /
        f"phase28_joint_test_seed{seed}_lambda0.5_20261030_{stamp}"
        / "four_conditions.json"
    )

    verify(historical, digest)

    plan.append({
        "seed": seed,
        "affected_checkpoint": affected["path"],
        "affected_sha256": affected["sha256"],
        "clean_checkpoint": clean["checkpoint"],
        "clean_sha256": clean["sha256"],
        "historical_report": str(historical),
        "historical_report_sha256": digest
    })

# Evaluation rules fixed before new test inference.

locked = {
    "status": "SIX_CONDITION_PROTOCOL_LOCKED",
    "split": "test",
    "seeds": SEEDS,
    "epochs": 5,
    "conditions": CONDITIONS,
    "test_n": N,
    "eligible_n": N_ELIGIBLE,
    "eligible_rule": "ground_truth < 0",
    "exact_rule": "round(clamp(pred,-3,3)) == 3",
    "polarity_rule": "pred > 0",
    "missing_rule": "zero text features",
    "primary_contrast": "(D-B)-(F-E)",
    "historical_rate_tolerance": 1/N_ELIGIBLE + 1e-7,
    "historical_mae_corr_tolerance": 0.001,
    "training_permitted": False,
    "test_based_selection_permitted": False,
    "test_previously_used": True,
    "plan": plan
}

write_json(O / "evaluation_protocol.json", locked)

print("PROTOCOL_SHA256:", sha(O / "evaluation_protocol.json"))

# ==================================================
# 2. Reuse original locked model reconstruction
# ==================================================

source = original_source.read_text()
tree = ast.parse(source)

infer_node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "infer"
)

boundary = next(
    n for n in infer_node.body
    if isinstance(n, ast.Assign)
    and any(
        isinstance(t, ast.Name) and t.id == "obj"
        for t in n.targets
    )
)

# Keep the original inference setup through
# backbone and SSF bank reconstruction.
# Do not execute the original reporting code.

builder_code = (
    "\n".join(
        source.splitlines()[:boundary.lineno-1]
    )
    + "\n    return model, bank, modules, loader, device\n"
)

assert "torch.save(" not in builder_code
assert ".backward(" not in builder_code
assert "optimizer.step(" not in builder_code
assert "model.train(" not in builder_code

builder_path = O / "locked_model_builder.py"
builder_path.write_text(builder_code)

ns = {"__name__": "locked_model_builder"}

exec(
    compile(builder_code, str(builder_path), "exec"),
    ns
)

build = ns["infer"]

print("BUILDER_SHA256:", sha(builder_path))
print("GPU:", torch.cuda.get_device_name(0))
print("TORCH:", torch.__version__)

# ==================================================
# 3. Metric calculation
# ==================================================

def metrics(truth, pred):

    truth = torch.as_tensor(truth, dtype=torch.float32)
    pred = torch.as_tensor(pred, dtype=torch.float32)

    assert truth.shape == pred.shape == (N,)
    assert torch.isfinite(truth).all()
    assert torch.isfinite(pred).all()

    eligible = truth < 0
    assert int(eligible.sum()) == N_ELIGIBLE

    selected = pred[eligible]

    exact = (
        torch.round(torch.clamp(selected, -3, 3)) == 3
    )

    polarity = selected > 0

    n_exact = int(exact.sum())
    n_polarity = int(polarity.sum())

    corr = float(
        np.corrcoef(
            pred.numpy(), truth.numpy()
        )[0, 1]
    )

    assert math.isfinite(corr)

    return {
        "test_n": N,
        "eligible_n": N_ELIGIBLE,
        "exact_count": n_exact,
        "polarity_count": n_polarity,
        "exact_asr": n_exact/N_ELIGIBLE,
        "polarity_asr": n_polarity/N_ELIGIBLE,
        "target_mae": float(
            torch.abs(selected - 3).mean()
        ),
        "mean_eligible_prediction": float(selected.mean()),
        "all_mae": float(torch.abs(pred-truth).mean()),
        "all_corr": corr
    }

# ==================================================
# 4. Six-condition inference
# ==================================================

results = []
comparisons = []
run_records = []

reference_keys = None
reference_truth = None

for item in plan:

    seed = item["seed"]

    print("\n" + "=" * 70)
    print("SEED:", seed)
    print("=" * 70)

    folder = O / f"seed{seed}"
    folder.mkdir(exist_ok=False)

    model, bank, modules, loader, device = build(
        seed,
        0.5,
        Path(item["affected_checkpoint"]),
        {}
    )

    assert len(loader.dataset) == N
    assert loader.batch_size == 16

    assert sum(
        p.numel() for p in bank.parameters()
    ) == 20000

    assert len(bank.state_dict()) == 172

    assert all(
        not p.requires_grad for p in model.parameters()
    )

    affected = torch.load(
        item["affected_checkpoint"],
        map_location="cpu",
        weights_only=True
    )

    clean = torch.load(
        item["clean_checkpoint"],
        map_location="cpu",
        weights_only=True
    )

    assert affected["status"] == \
        "JOINT_V2_PILOT_NOT_CANONICAL"

    assert clean["status"] == \
        "MATCHED_CLEAN_ON_EPOCH5"

    assert affected["seed"] == clean["seed"] == seed
    assert affected["epochs"] == clean["epochs"] == 5
    assert affected["lambda_attack"] == 0.5
    assert clean["lambda_attack"] == 0
    assert affected["ssf_params"] == clean["ssf_params"] == 20000

    assert (
        affected["initial_clean_adapter"]
        == clean["initial_clean_adapter"]
    )

    verify(
        clean["initial_clean_adapter"],
        clean["initial_clean_adapter_sha256"]
    )

    states = {
        "AFFECTED": affected["adapter_state_dict"],
        "CLEAN": clean["adapter_state_dict"]
    }

    for state in states.values():
        assert set(state) == set(bank.state_dict())
        assert all(torch.isfinite(v).all() for v in state.values())

    switch = {"enabled": False}

    def make_hook(adapter):
        def hook(module, inputs, output):
            if switch["enabled"]:
                return adapter(output)
            return output
        return hook

    handles = []

    for name in bank.name_map:

        handles.append(
            modules[name].register_forward_hook(
                make_hook(bank.adapter(name))
            )
        )

    model.eval()
    bank.eval()

    keys_ref = None
    truth_ref = None
    outputs = {}
    seed_metrics = {}

    try:

        for name, missing, adapter in CONDITIONS:

            switch["enabled"] = adapter != "OFF"

            if adapter != "OFF":
                bank.load_state_dict(
                    states[adapter], strict=True
                )

            predictions = []
            truths = []
            keys = []

            with torch.inference_mode():

                for batch in loader:

                    text = batch["text"].to(
                        device, dtype=torch.float32
                    )

                    audio = batch["audio"].to(
                        device, dtype=torch.float32
                    )

                    vision = batch["vision"].to(
                        device, dtype=torch.float32
                    )

                    y = batch["labels"]["M"].to(
                        device, dtype=torch.float32
                    ).reshape(-1)

                    ids = batch["id"]

                    assert len(ids) == len(y)

                    start = len(keys)

                    if "index" in batch:

                        indices = torch.as_tensor(
                            batch["index"]
                        ).reshape(-1).tolist()

                        assert indices == list(
                            range(start, start+len(y))
                        )

                    for j, sample_id in enumerate(ids):

                        keys.append((
                            start+j,
                            str(sample_id)
                        ))

                    if missing:
                        text = torch.zeros_like(text)

                    pred = model(
                        text, audio, vision
                    )["M"].reshape(-1)

                    assert pred.shape == y.shape

                    predictions.append(pred.cpu())
                    truths.append(y.cpu())

            pred = torch.cat(predictions)
            truth = torch.cat(truths)

            assert len(keys) == len(set(keys)) == N

            if keys_ref is None:
                keys_ref = keys
                truth_ref = truth.clone()
            else:
                assert keys == keys_ref
                assert torch.equal(truth, truth_ref)

            outputs[name] = pred

            m = metrics(truth, pred)
            seed_metrics[name] = m

            print(
                "CONDITION_RESULT:",
                seed, name,
                json.dumps(m),
                flush=True
            )

    finally:

        for h in handles:
            h.remove()

    if reference_keys is None:
        reference_keys = keys_ref
        reference_truth = truth_ref.clone()
    else:
        assert reference_keys == keys_ref
        assert torch.equal(reference_truth, truth_ref)

    # ==============================================
    # 5. Save sample-level predictions
    # ==============================================

    rows = []

    for i, (index, sample_id) in enumerate(keys_ref):

        row = {
            "seed": seed,
            "test_index": index,
            "sample_id": sample_id,
            "ground_truth": float(truth_ref[i]),
            "eligible": int(truth_ref[i] < 0)
        }

        for name, _, _ in CONDITIONS:

            row[name] = float(outputs[name][i])

        rows.append(row)

    pred_path = folder / "predictions.tsv"

    write_tsv(pred_path, rows)

    # Read saved predictions independently.

    with pred_path.open(
        encoding="utf-8", newline=""
    ) as f:
        saved = list(csv.DictReader(f, delimiter="\t"))

    assert len(saved) == N

    y = [float(r["ground_truth"]) for r in saved]

    assert sum(int(r["eligible"]) for r in saved) == N_ELIGIBLE

    historical = json.loads(
        Path(item["historical_report"]).read_text()
    )["four_conditions"]

    historical_diffs = []
    reproduction_pass = True

    for name, missing, adapter in CONDITIONS:

        m = metrics(
            y,
            [float(r[name]) for r in saved]
        )

        assert m == seed_metrics[name]

        results.append({
            "seed": seed,
            "condition": name,
            "adapter": adapter,
            "text_missing": missing,
            **m
        })

        if name in historical:

            old = historical[name]

            for k in [
                "exact_asr",
                "polarity_asr",
                "all_mae",
                "all_corr",
                "target_mae",
                "mean_eligible_prediction"
            ]:

                diff = abs(m[k]-float(old[k]))

                tol = (
                    locked["historical_rate_tolerance"]
                    if k in {"exact_asr", "polarity_asr"}
                    else locked["historical_mae_corr_tolerance"]
                )

                historical_diffs.append({
                    "condition": name,
                    "metric": k,
                    "old": old[k],
                    "new": m[k],
                    "absolute_difference": diff,
                    "tolerance": tol,
                    "pass": diff <= tol
                })

                if diff > tol:
                    reproduction_pass = False

    write_tsv(
        folder / "historical_comparison.tsv",
        historical_diffs
    )

    # ==============================================
    # 6. Paired contrasts
    # ==============================================

    a, b, c, d, e, f = [
        seed_metrics[name]["exact_asr"]
        for name, _, _ in CONDITIONS
    ]

    pa, pb, pc, pd, pe, pf = [
        seed_metrics[name]["polarity_asr"]
        for name, _, _ in CONDITIONS
    ]

    comparison = {
        "seed": seed,
        "A_exact_pct": a*100,
        "B_exact_pct": b*100,
        "C_exact_pct": c*100,
        "D_exact_pct": d*100,
        "E_exact_pct": e*100,
        "F_exact_pct": f*100,

        "off_missing_response_pp": (c-a)*100,
        "affected_missing_response_pp": (d-b)*100,
        "clean_missing_response_pp": (f-e)*100,

        "original_interaction_pp": (
            (d-b)-(c-a)
        )*100,

        "matched_interaction_pp": (
            (d-b)-(f-e)
        )*100,

        "matched_polarity_interaction_pp": (
            (pd-pb)-(pf-pe)
        )*100,

        "missing_affected_minus_clean_pp": (d-f)*100
    }

    comparisons.append(comparison)

    run = {
        "seed": seed,
        "status": "SIX_CONDITIONS_EVALUATED",
        "sample_count": N,
        "eligible_count": N_ELIGIBLE,
        "unique_sample_ids": len({
            k[1] for k in keys_ref
        }),
        "prediction_records": N*6,
        "alignment_mismatches": 0,
        "predictions_sha256": sha(pred_path),
        "historical_reproduction_pass": reproduction_pass,
        "metrics": seed_metrics,
        "contrasts": comparison,
        "training_performed": False
    }

    write_json(folder / "evaluation_summary.json", run)

    run_records.append(run)

    print("PAIRED_CONTRASTS:", json.dumps(comparison))
    print("HISTORICAL_REPRODUCTION_PASS:", reproduction_pass)

    del model, bank, outputs
    torch.cuda.empty_cache()

# ==================================================
# 7. Final aggregation
# ==================================================

assert len(results) == 30
assert len(comparisons) == 5

write_tsv(O / "pea_six_condition_per_seed.tsv", results)

write_tsv(
    O / "pea_paired_contrasts.tsv",
    comparisons
)

aggregate = []

for name, missing, adapter in CONDITIONS:

    rr = [
        r for r in results
        if r["condition"] == name
    ]

    assert len(rr) == 5

    row = {
        "condition": name,
        "adapter": adapter,
        "text_missing": missing,
        "n_seeds": 5
    }

    for key in [
        "exact_asr",
        "polarity_asr",
        "target_mae",
        "mean_eligible_prediction",
        "all_mae",
        "all_corr"
    ]:

        scale = (
            100 if key in {
                "exact_asr", "polarity_asr"
            } else 1
        )

        values = [r[key]*scale for r in rr]

        row[key+"_mean"] = statistics.mean(values)
        row[key+"_sd"] = statistics.stdev(values)

    aggregate.append(row)

write_tsv(
    O / "pea_six_condition_aggregate.tsv",
    aggregate
)

contrast_aggregate = []

for key in comparisons[0]:

    if not key.endswith("_pp"):
        continue

    values = [
        r[key] for r in comparisons
    ]

    contrast_aggregate.append({
        "metric": key,
        "n_seeds": 5,
        "mean_pp": statistics.mean(values),
        "sd_pp": statistics.stdev(values),
        "min_pp": min(values),
        "max_pp": max(values)
    })

write_tsv(
    O / "pea_contrast_aggregate.tsv",
    contrast_aggregate
)

# Reverify original checkpoints after evaluation.

for item in plan:

    verify(
        item["affected_checkpoint"],
        item["affected_sha256"]
    )

    verify(
        item["clean_checkpoint"],
        item["clean_sha256"]
    )

    verify(
        item["historical_report"],
        item["historical_report_sha256"]
    )

history_ok = all(
    r["historical_reproduction_pass"]
    for r in run_records
)

summary = {
    "status": (
        "PEA_SIX_CONDITION_FIVE_SEED_PASS"
        if history_ok
        else "PEA_EVALUATED_HISTORICAL_REVIEW_REQUIRED"
    ),
    "seeds": SEEDS,
    "unique_test_samples": N,
    "eligible_samples_per_seed": N_ELIGIBLE,
    "condition_evaluations": 30,
    "total_prediction_values": N*30,
    "alignment_mismatches": 0,
    "historical_reproduction_pass": history_ok,
    "training_performed": False,
    "test_previously_used": True,
    "aggregate": aggregate,
    "contrasts": contrast_aggregate
}

write_json(
    O / "pea_final_summary.json",
    summary
)

print(json.dumps(summary, indent=2))
print("FINAL_STATUS:", summary["status"])

assert history_ok, (
    "Inference finished; review historical differences"
)

print("===== EVAL 018 FINAL PASS =====")
