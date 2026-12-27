from pathlib import Path
from collections import Counter
import os
import csv
import json
import hashlib
import shutil
import subprocess
import yaml

R = Path(os.environ["REVISION"])
W = Path(os.environ["WORK"])
O = Path(os.environ["OUT"])

V = (
    Path(os.environ["ARCHIVE"])
    / "Vast_50058272_FULL_20261109/workspace"
)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(8*1024**2),b""):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def save(p,obj):
    Path(p).write_text(
        json.dumps(obj,indent=2,ensure_ascii=False)
    )

def rows(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def write_tsv(p,data):
    assert data
    with Path(p).open("w",newline="") as f:
        writer = csv.DictWriter(
            f,fieldnames=list(data[0]),delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(data)

def config(p):
    raw = yaml.safe_load(Path(p).read_text())
    return raw.get("config",raw)

print("="*70)
print("MiTBA AUDIT 045")
print("FINAL EVIDENCE INTEGRATION")
print("="*70)

# ==================================================
# 1. Verify final training configuration handoff
# ==================================================

A42 = R / "AUDIT042_FOOD101_PROVENANCE_g8jN0g"
A43 = R / "AUDIT043_FOOD101_FINAL_LINEAGE_A8YIgV"
A44 = R / "AUDIT044_FOOD101_DATAMODULE_3IVImL"

lineage = load(A43 / "final_lineage_summary.json")

assert lineage["models"] == 15
assert lineage["model_pairs_compared"] == 105
assert lineage["unexpected_difference_pairs"] == 0
assert lineage["frozen_scope_equal_across_all_models"]
assert lineage["vision_source_review_resolved"]

assert "AUDIT044_SOURCE_INSPECTION_COMPLETE" in (
    A44 / "console.log"
).read_text()

mask_rows = rows(A42 / "training_mask_path_audit.tsv")

assert len(mask_rows) == 8

mask_map = {
    (int(r["seed"]),r["split"]):r
    for r in mask_rows
}

training_roots = {
    20:R / "TRAIN033_FOOD101_SEED20_JIY4UL",
    **{
        s:R / "TRAIN034_FOOD101_REP3_R8r2Ys" / f"Seed{s}"
        for s in [1,8,26]
    }
}

config_checks = []

for seed,folder in training_roots.items():

    p = folder / "locked_config.yaml"
    protocol = load(folder / "training_protocol.json")

    assert sha(p) == protocol["config_sha256"]

    c = config(p)

    assert int(c["seed"]) == seed
    assert c["datasets"] == ["Food101"]
    assert c["simulate_missing"] is False
    assert c["use_loss_attack"] is False
    assert float(c["lambda_attack"]) == 0
    assert c["test_only"] is False

    ratios = dict(c["missing_ratio"])
    types = dict(c["missing_type"])

    # Reproduce BaseDataModule's effective
    # configuration override rules.

    if c["test_ratio"] is not None:
        ratios["val"] = c["test_ratio"]
        ratios["test"] = c["test_ratio"]

    if c["test_type"] is not None:
        types["val"] = c["test_type"]
        types["test"] = c["test_type"]

    for split in ["train","val","test"]:

        assert float(ratios[split]) == 0.7
        assert types[split] == "image"

        root = Path(c["missing_table_root"])

        if not root.is_absolute():
            root = W / root

        tag = str(ratios[split]).replace(".","")

        mask = root / (
            f"food101_{split}_missing_"
            f"{types[split]}_{tag}_seed_{seed}.pt"
        )

        assert mask.is_file(),mask

        digest = sha(mask)

        if split in ["train","val"]:

            ref = mask_map[(seed,split)]

            assert mask.resolve() == Path(
                ref["configured_candidate"]
            ).resolve()

            assert digest == ref["reference_sha256"]

        config_checks.append({
            "seed":seed,
            "split":split,
            "config":str(p),
            "config_sha256":sha(p),
            "test_ratio_override":c["test_ratio"],
            "test_type_override":c["test_type"],
            "effective_missing_ratio":ratios[split],
            "effective_missing_type":types[split],
            "mask_path":str(mask),
            "mask_sha256":digest,
            "reference_match":
                "PASS" if split in ["train","val"]
                else "EXISTS_AND_HASH_RECORDED",
            "historical_file_open_trace_proven":False
        })

        print("EFFECTIVE_CONFIG_PASS:",seed,split)

assert len(config_checks) == 12

# ==================================================
# 2. Verify DataModule sources against archive
# ==================================================

source_hashes = {
    "clip/datamodules/__init__.py":
        "2193f6722814ec588c699ee872d549544d6821cd07a76e46f0d4b07ae5403e7d",
    "clip/datamodules/datamodule_base.py":
        "40bfb1911b18a5f9e22f9fc487540a606e9c33027e2a38b40fc1dca13fbfbda8",
    "clip/datamodules/food101_datamodule.py":
        "1d7fc6cad2136cbfb9aa1a3e7f7958aa2fc0fa9bf29ed38128543b43ef212d4c",
    "clip/datamodules/multitask_datamodule.py":
        "7c500d51727a8394e5687ac8ad829e4de3c7448c051ca48db1786b22ec17e96f",
    "clip/datasets/food101_dataset.py":
        "cedb1281a871b2aca600f132ea6ac196596f91f0df46697d3c657348798b7735"
}

source_checks = []

for rel,expected in source_hashes.items():

    local = W / rel
    archived = V / "DPL_NoPrompt" / rel

    assert sha(local) == expected

    archive_digest = (
        sha(archived) if archived.is_file() else None
    )

    status = (
        "MATCH" if archive_digest == expected
        else "REVIEW"
    )

    source_checks.append({
        "relative_path":rel,
        "local_path":str(local),
        "local_sha256":expected,
        "archive_path":str(archived),
        "archive_sha256":archive_digest,
        "archive_comparison":status
    })

    print("DATAMODULE_SOURCE:",rel,status)

# ==================================================
# 3. Define canonical evidence scope
# ==================================================

groups = [
    (
        "01_Canonical_Grid",
        "AUDIT023_FINAL_GRID_nOwPjC",
        "canonical_evidence_final_summary.json",
        "CANONICAL_330_METRIC_EVIDENCE_CLASSIFIED"
    ),
    (
        "02_Food101",
        "EVAL011_Complete_CeLUUw",
        "food101_final_summary.json",
        "FOOD101_COMPLETE_AND_IMAGE70_PASS"
    ),
    (
        "02_Food101",
        "EVAL037_FOOD101_CLEAN_jJkK6K",
        "food101_clean_final_summary.json",
        "FOOD101_CLEAN_FIVE_SEED_FULL_PASS"
    ),
    (
        "02_Food101",
        "ANALYSIS038_FOOD101_4CELL_UjDLxo",
        "four_cell_final_summary.json",
        "FOOD101_FOUR_CELL_ANALYSIS_PASS"
    ),
    (
        "03_MMIMDb",
        "EVAL014_MMIMDb_Uxchch",
        "mmimdb_final_summary.json",
        "MMIMDB_FIVE_SEED_PAIRED_PASS"
    ),
    (
        "03_MMIMDb",
        "EVAL029_MMIMDb_CLEAN_z2TSbu",
        "mmimdb_clean_final_summary.json",
        "MMIMDB_CLEAN_FIVE_SEED_FULL_PASS"
    ),
    (
        "03_MMIMDb",
        "ANALYSIS030_MMIMDb_4CELL_NmaznM",
        "four_cell_final_summary.json",
        "MMIMDB_FOUR_CELL_ANALYSIS_PASS"
    ),
    (
        "04_PEA",
        "EVAL018_PEA_SIX_CONDITIONS_qdONnQ",
        "pea_final_summary.json",
        "PEA_SIX_CONDITION_FIVE_SEED_PASS"
    ),
    (
        "05_CMPT",
        "AUDIT020_CMPT_FINAL_mWVcdX",
        "cmpt_final_audit_summary.json",
        "CMPT_EVIDENCE_CLASSIFICATION_COMPLETE"
    ),
    (
        "06_Unified_Method",
        "ANALYSIS039_R1_METHOD_COMPARISON_h6ygbA",
        "method_comparison_final_summary.json",
        "DPL_METHOD_COMPARISON_PASS"
    ),
    (
        "06_Unified_Method",
        "PREFLIGHT040_PEA_INTEGRATION_6NhkaF",
        "preflight040_summary.json",
        "PEA_INTEGRATION_PREFLIGHT_COMPLETE"
    ),
    (
        "06_Unified_Method",
        "ANALYSIS041_UNIFIED_METHOD_5x95nQ",
        "unified_final_summary.json",
        "UNIFIED_METHOD_ANALYSIS_PASS"
    ),
    (
        "07_Provenance",
        A42.name,
        "provenance_inventory_summary.json",
        "FOOD101_PROVENANCE_INVENTORY_COMPLETE"
    ),
    (
        "07_Provenance",
        A43.name,
        "final_lineage_summary.json",
        "FOOD101_LINEAGE_REVIEW_COMPLETE"
    ),
    (
        "07_Provenance",
        A44.name,
        None,
        None
    ),
    (
        "07_Provenance",
        "PREFLIGHT027_MASK_MATCH_A4u53c",
        "resolved_control_audit_summary.json",
        "RESOLVED_CONTROL_MASK_AUDIT_COMPLETE"
    ),
    (
        "07_Provenance",
        "TRAIN034_FOOD101_REP3_R8r2Ys",
        "queue_final_summary.json",
        "FOOD101_FOUR_NEW_MATCHED_CLEAN_PASS"
    )
]

manifest = []
group_checks = []

# ==================================================
# 4. Copy compact evidence, never model weights
# ==================================================

allowed = {
    ".tsv",".json",".txt",".log",
    ".py",".yaml",".md",".diff"
}

for category,dirname,summary_name,status in groups:

    src = R / dirname
    dst = O / category / dirname

    assert src.is_dir(),src

    if summary_name is not None:

        summary = load(src / summary_name)

        assert summary["status"] == status,(
            src,summary.get("status"),status
        )

    checksum = src / "SHA256SUMS.txt"

    if checksum.is_file():

        subprocess.run(
            ["sha256sum","-c",checksum.name],
            cwd=src,
            check=True
        )

        integrity = "EXISTING_MANIFEST_PASS"

    else:
        integrity = "NEW_COPY_HASH_ONLY"

    dst.mkdir(parents=True,exist_ok=False)

    count = 0

    for p in sorted(src.iterdir()):

        if not p.is_file():
            continue

        if p.suffix.lower() not in allowed:
            continue

        # Original per-sample predictions, datasets and
        # checkpoints remain in the source directories.

        if p.name == "predictions.tsv":
            continue

        if p.stat().st_size > 50*1024**2:

            manifest.append({
                "category":category,
                "source":str(p),
                "package_path":"",
                "bytes":p.stat().st_size,
                "sha256":sha(p),
                "copy_status":"REFERENCE_ONLY"
            })

            continue

        target = dst / p.name

        digest = sha(p)

        shutil.copy2(p,target)

        assert sha(target) == digest
        assert sha(p) == digest

        manifest.append({
            "category":category,
            "source":str(p),
            "package_path":str(target.relative_to(O)),
            "bytes":p.stat().st_size,
            "sha256":digest,
            "copy_status":"COPIED_AND_VERIFIED"
        })

        count += 1

    assert count > 0

    group_checks.append({
        "category":category,
        "source_directory":str(src),
        "expected_status":status,
        "integrity_level":integrity,
        "copied_files":count
    })

    print("EVIDENCE_GROUP_PASS:",dirname,count)

# ==================================================
# 5. Preserve final configuration and audit results
# ==================================================

prov = O / "07_Provenance"
meta = O / "08_Manifest"

meta.mkdir()

write_tsv(
    prov / "effective_training_mask_checks.tsv",
    config_checks
)

write_tsv(
    prov / "datamodule_source_comparisons.tsv",
    source_checks
)

# Preserve the actual locked YAML and training protocol.

for seed,folder in training_roots.items():

    dst = prov / f"NewClean_Seed{seed}"
    dst.mkdir()

    for name in [
        "locked_config.yaml",
        "training_protocol.json",
        "formal_training_summary.json"
    ]:

        p = folder / name
        target = dst / name

        shutil.copy2(p,target)

        assert sha(p) == sha(target)

        manifest.append({
            "category":"07_Provenance",
            "source":str(p),
            "package_path":str(target.relative_to(O)),
            "bytes":p.stat().st_size,
            "sha256":sha(p),
            "copy_status":"COPIED_AND_VERIFIED"
        })

write_tsv(meta / "MiTBA_Evidence_Manifest.tsv",manifest)
write_tsv(meta / "source_group_checks.tsv",group_checks)

# ==================================================
# 6. Explicit evidence boundaries
# ==================================================

limitations = {
    "Food101":(
        "Matched archived configurations and masks; "
        "identical final frozen-scope checkpoint tensors. "
        "Historical runtime and full initialization "
        "identity are not proven."
    ),
    "MMIMDb":(
        "Matched sample-pair analysis. "
        "Test split reused."
    ),
    "PEA":(
        "Joint-strict five-seed pilot. "
        "Exact target and polarity remain distinct. "
        "Adapter OFF shares one backbone."
    ),
    "CMPT":(
        "Exploratory evidence with test-based checkpoint "
        "selection; no independent holdout."
    ),
    "UnifiedMethod":(
        "Known-target retrospective sensitivity analysis. "
        "Thresholds 5 and 10 are not independently calibrated. "
        "No validated detector superiority claim."
    ),
    "CanonicalGrid":(
        "330 historical attack conditions classified "
        "by evidence level; not 330 independently "
        "reproduced experiments."
    ),
    "PackageScope":(
        "Compact evidence bundle, not a standalone "
        "full reproduction archive."
    )
}

save(meta / "evidence_limitations.json",limitations)

result = {
    "status":"FINAL_EVIDENCE_PACKAGE_COMPLETE",
    "source_groups":len(group_checks),
    "manifest_records":len(manifest),
    "copied_files":sum(
        r["copy_status"]=="COPIED_AND_VERIFIED"
        for r in manifest
    ),
    "reference_only_files":sum(
        r["copy_status"]=="REFERENCE_ONLY"
        for r in manifest
    ),
    "effective_training_config_checks":12,
    "train_val_mask_reference_matches":8,
    "datamodule_source_checks":len(source_checks),
    "datamodule_archive_matches":sum(
        r["archive_comparison"]=="MATCH"
        for r in source_checks
    ),
    "datamodule_archive_reviews":sum(
        r["archive_comparison"]=="REVIEW"
        for r in source_checks
    ),
    "food101_frozen_scope_tensors_equal":297,
    "food101_checkpoint_pairs_compared":105,
    "historical_runtime_identity_proven":False,
    "independent_holdout":False,
    "detector_validated":False,
    "training_performed":False,
    "inference_performed":False,
    "source_files_modified":False,
    "public_release_authorized":False
}

# Verify copied files and their original sources again.

for r in manifest:

    assert sha(r["source"]) == r["sha256"]

    if r["package_path"]:
        assert sha(O/r["package_path"]) == r["sha256"]

save(meta / "final_evidence_summary.json",result)

print("\n===== FINAL EVIDENCE SUMMARY =====")
print(json.dumps(result,indent=2))

print("===== AUDIT 045 PACKAGE COMPLETE =====")
