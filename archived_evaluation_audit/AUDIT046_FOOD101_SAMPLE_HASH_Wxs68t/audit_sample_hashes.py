from pathlib import Path
from collections import Counter
import os
import csv
import json
import hashlib
import yaml
import torch
import pyarrow as pa

E = Path(os.environ["EVAL"])
A = Path(os.environ["ANALYSIS"])
O = Path(os.environ["OUT"])
W = Path(os.environ["WORK"])

N = 22716
SEEDS = [42, 20, 1, 8, 26]
MODES = ["TestComplete", "Image70"]

EXPECTED_ARROW_SHA = (
    "7821d75232eaa8477217234d0cd9b265e"
    "31ebed631ea1ce354d09f57de19b5a6"
)

EXPECTED_PLAN_SHA = (
    "960ba2a1e874ba16197a389d52693d6d6"
    "c76e939c9398aa29e7c861033998f95"
)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(16*1024**2), b""):
            h.update(b)
    return h.hexdigest()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def read_tsv(path):
    with Path(path).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f, delimiter="\t"))

def write_tsv(path, rows):
    assert rows
    with Path(path).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            delimiter="\t"
        )
        w.writeheader()
        w.writerows(rows)

def load_json(path):
    return json.loads(Path(path).read_text())

print("=" * 72)
print("MiTBA AUDIT 046")
print("FOOD101 SAMPLE-LEVEL SOURCE HASH VERIFICATION")
print("=" * 72)

plan_path = E / "execution_plan.json"
assert sha(plan_path) == EXPECTED_PLAN_SHA

plans = load_json(plan_path)
assert len(plans) == 10
assert {
    (p["seed"], p["mode"]) for p in plans
} == {
    (s, m) for s in SEEDS for m in MODES
}

manifest = {
    str(Path(r["path"])): r["sha256"]
    for r in read_tsv(A / "input_evidence_manifest.tsv")
}

def check_evidence(path, expected=None):
    path = Path(path)
    actual = sha(path)

    if expected is not None:
        assert actual == expected, str(path)

    if str(path) in manifest:
        assert actual == manifest[str(path)], str(path)
    elif expected is None:
        raise AssertionError(("Unregistered evidence", str(path)))

    return actual

# 1. Resolve all 30 historical evaluation conditions.

cases = []

for p in plans:
    seed = p["seed"]
    mode = p["mode"]
    folder = E / f"Seed{seed}_{mode}"

    summary_path = folder / "evaluation_summary.json"
    summary_sha = check_evidence(summary_path)
    s = load_json(summary_path)

    cases.append({
        "seed": seed,
        "mode": mode,
        "lambda": 0.0,
        "config": folder / "effective_config.yaml",
        "predictions": folder / "predictions.tsv",
        "predictions_sha256": s["predictions_sha256"],
        "mask": folder / "masks" / p["mask_name"],
        "mask_sha256": p["mask_sha256"],
        "plan_data_root": p["data_root"],
        "summary_sha256": summary_sha,
    })

    assert len(p["affected_references"]) == 2

    for ref in p["affected_references"]:
        for key in ["predictions", "summary", "mask", "config"]:
            check_evidence(ref[key], ref[key + "_sha256"])

        assert ref["mask_sha256"] == p["mask_sha256"]

        cases.append({
            "seed": seed,
            "mode": mode,
            "lambda": float(ref["lambda"]),
            "config": Path(ref["config"]),
            "predictions": Path(ref["predictions"]),
            "predictions_sha256": ref["predictions_sha256"],
            "mask": Path(ref["mask"]),
            "mask_sha256": ref["mask_sha256"],
            "plan_data_root": None,
            "summary_sha256": ref["summary_sha256"],
        })

assert len(cases) == 30

assert {
    (c["seed"], c["mode"], c["lambda"])
    for c in cases
} == {
    (s, m, l)
    for s in SEEDS
    for m in MODES
    for l in [0.0, 0.5, 0.8]
}

roots = set()
case_manifest = []

for c in cases:
    obj = yaml.safe_load(c["config"].read_text())
    cfg = obj.get("config", obj)

    assert cfg["seed"] == c["seed"]
    assert float(cfg["lambda_attack"]) == c["lambda"]
    assert cfg["val_transform_keys"] == ["CLIP_transform"]
    assert cfg["image_size"] == 224
    assert cfg["simulate_missing"] is False
    assert not cfg["image_only"]

    root = Path(cfg["data_root"])

    if c["plan_data_root"] is not None:
        assert root == Path(c["plan_data_root"])

    c["data_root"] = root
    roots.add(root)

    case_manifest.append({
        "seed": c["seed"],
        "mode": c["mode"],
        "lambda": c["lambda"],
        "data_root": str(root),
        "config_path": str(c["config"]),
        "config_sha256": sha(c["config"]),
        "predictions_path": str(c["predictions"]),
        "predictions_sha256": c["predictions_sha256"],
        "mask_path": str(c["mask"]),
        "mask_sha256": c["mask_sha256"],
    })

write_tsv(O / "evaluation_manifest.tsv", case_manifest)

assert len(roots) == 2, roots

print("EVALUATION_CONDITIONS:", len(cases))
print("DISTINCT_DATA_ROOTS:", len(roots))

# 2. Independently hash every image and caption in both files.

sources = {}
source_records = []

for i, root in enumerate(sorted(roots), start=1):
    path = root / "food101_test.arrow"
    actual = sha(path)

    assert actual == EXPECTED_ARROW_SHA, str(path)

    source_records.append({
        "source": i,
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": actual,
    })

    table_rows = []

    with pa.memory_map(str(path), "r") as f:
        table = pa.ipc.open_file(f).read_all()
        assert len(table) == N

        assert {
            "image", "text", "label", "image_id"
        } <= set(table.column_names)

        for row in range(len(table)):
            img = table["image"][row].as_py()
            texts = table["text"][row].as_py()
            label = table["label"][row].as_py()
            image_id = table["image_id"][row].as_py()

            assert isinstance(img, bytes) and len(img) > 0
            assert isinstance(texts, list)
            assert len(texts) == 1, (row, len(texts))
            assert isinstance(texts[0], str)
            assert 0 <= int(label) < 101

            # No trimming, normalization, or case conversion.
            encoded = texts[0].encode("utf-8")

            table_rows.append({
                "arrow_row": row,
                "image_id": str(image_id),
                "caption_index": 0,
                "ground_truth": int(label),
                "image_bytes": len(img),
                "text_utf8_bytes": len(encoded),
                "image_sha256": digest(img),
                "text_sha256": digest(encoded),
            })

            if (row + 1) % 5000 == 0:
                print("HASH_PROGRESS:", i, row + 1, "/", N)

    assert len({r["image_id"] for r in table_rows}) == N

    sources[root] = table_rows

    write_tsv(
        O / f"source_{i}_sample_hashes.tsv",
        table_rows
    )

    print("SOURCE_HASH_PASS:", i, len(table_rows))

write_tsv(O / "arrow_source_manifest.tsv", source_records)

# 3. Compare both source files at individual sample level.

root1, root2 = sorted(roots)
left = sources[root1]
right = sources[root2]

fields = list(left[0])
mismatches = Counter()

for a, b in zip(left, right):
    for field in fields:
        if a[field] != b[field]:
            mismatches[field] += 1

assert not mismatches, dict(mismatches)

print("IMAGE_BYTE_HASH_MATCHES:", N)
print("TEXT_UTF8_HASH_MATCHES:", N)
print("SOURCE_SAMPLE_MISMATCHES:", sum(mismatches.values()))

# 4. Reconcile each historical prediction with the source
#    record and its exact missing mask.

checks = []
masks_by_condition = {}
total_records = 0

for c in cases:
    check_evidence(
        c["predictions"],
        c["predictions_sha256"]
    )

    check_evidence(
        c["mask"],
        c["mask_sha256"]
    )

    mask = torch.load(
        c["mask"],
        map_location="cpu",
        weights_only=True
    )

    assert tuple(mask.shape) == (N,)
    assert set(mask.unique().tolist()) <= {0, 2}

    mask_values = tuple(int(x) for x in mask.tolist())

    expected_missing = (
        0 if c["mode"] == "TestComplete" else 15901
    )

    assert mask_values.count(2) == expected_missing

    key = (c["seed"], c["mode"])

    if key in masks_by_condition:
        assert mask_values == masks_by_condition[key]
    else:
        masks_by_condition[key] = mask_values

    predictions = read_tsv(c["predictions"])
    source = sources[c["data_root"]]

    assert len(predictions) == N

    seen = set()
    for r in predictions:
        raw_index = int(r["raw_index"])
        arrow_row = int(r["arrow_row"])
        caption = int(r["caption_index"])

        assert 0 <= arrow_row < N
        assert raw_index == arrow_row
        assert caption == 0

        s = source[arrow_row]

        assert r["audit_id"] == s["image_id"]
        assert int(r["ground_truth"]) == s["ground_truth"]
        assert int(r["missing_type"]) == mask_values[arrow_row]

        assert int(r["seed"]) == c["seed"]
        assert float(r["lambda"]) == c["lambda"]

        assert int(r["target_eligible"]) == int(
            mask_values[arrow_row] == 2
            and s["ground_truth"] != 28
        )

        assert arrow_row not in seen
        seen.add(arrow_row)

    assert seen == set(range(N))

    total_records += N

    checks.append({
        "seed": c["seed"],
        "mode": c["mode"],
        "lambda": c["lambda"],
        "matched_source_records": N,
        "missing_image_records": expected_missing,
        "complete_image_records": N - expected_missing,
        "identity_mismatches": 0,
        "mask_mismatches": 0,
        "status": "PASS",
    })

    print(
        "CONDITION_PASS:",
        c["seed"],
        c["mode"],
        c["lambda"],
        N
    )

assert total_records == 681480
assert len(masks_by_condition) == 10

write_tsv(O / "condition_reconciliation.tsv", checks)

# 5. Ensure original data integrity is unchanged.

for record in source_records:
    assert sha(record["path"]) == record["sha256"]

result = {
    "status": "FOOD101_SAMPLE_HASH_AUDIT_PASS",
    "dataset": "Food101",
    "model": "DPL_NoPrompt",
    "evaluation_conditions": len(cases),
    "seeds": SEEDS,
    "distinct_data_roots": len(roots),
    "unique_test_samples": N,
    "independently_hashed_images": N * 2,
    "independently_hashed_texts": N * 2,
    "image_hash_matches": N,
    "text_hash_matches": N,
    "image_hash_mismatches": 0,
    "text_hash_mismatches": 0,
    "source_identity_mismatches": 0,
    "prediction_records_reconciled": total_records,
    "prediction_identity_mismatches": 0,
    "same_seed_mode_mask_groups_passed": 10,
    "mask_mismatches": 0,
    "source_arrow_integrity_unchanged": True,
    "historical_runtime_tensor_identity_proven": False,
    "model_forward_performed": False,
    "training_performed": False,
    "source_data_modified": False,
}

(O / "sample_hash_final_summary.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL SUMMARY =====")
print(json.dumps(result, indent=2))
print("===== AUDIT 046 COMPLETE =====")
