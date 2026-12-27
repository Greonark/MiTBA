from pathlib import Path
from collections import Counter, defaultdict
import os
import csv
import json
import hashlib
import itertools
import re

A = Path(os.environ["AUDIT"])
P = Path(os.environ["PRE"])
W = Path(os.environ["WORK"])
O = Path(os.environ["OUT"])

V = (
    Path(os.environ["ARCHIVE"])
    / "Vast_50058272_FULL_20261109/workspace"
)

SEEDS = [42,20,1,8,26]
LAMBDAS = [0.0,0.5,0.8]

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
            f,fieldnames=list(data[0]),delimiter="\t"
        )
        w.writeheader()
        w.writerows(data)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(8*1024**2),b""):
            h.update(b)
    return h.hexdigest()

s = load(A / "provenance_inventory_summary.json")

assert s["status"] == \
    "FOOD101_PROVENANCE_INVENTORY_COMPLETE"

assert s["comparison_checkpoints_verified"] == 15
assert s["tensor_fingerprint_records"] == 4590
assert s["configured_mask_candidate_matches"] == 8

# ==================================================
# 1. Confirm source freezing policy
# ==================================================

module = W / "clip/modules/clip_missing_aware_prompt_module.py"

manifest = load(P / "training_source_manifest.json")

entry = next(
    x for x in manifest
    if x["relative_path"] ==
    "clip/modules/clip_missing_aware_prompt_module.py"
)

assert sha(module) == entry["sha256"]
assert sha(entry["path"]) == entry["sha256"]

source = module.read_text()

freeze_terms = [
    'self.model.named_parameters()',
    '"prompt_learner" not in name',
    '"prompt" not in name',
    "'ln_final' not in name",
    "'ln_post' not in name",
    "name.split('.')[-1]!='proj'",
    'param.requires_grad_(False)'
]

assert all(t in source for t in freeze_terms)

def scope(name):

    if name.startswith("model."):

        inner = name[len("model."):]

        if (
            "prompt_learner" in inner
            or "prompt" in inner
            or "ln_final" in inner
            or "ln_post" in inner
            or inner.split(".")[-1] == "proj"
        ):
            return "BACKBONE_TRAINING_ALLOWED"

        return "BACKBONE_FREEZE_POLICY"

    if name.startswith("food101_pl_head."):
        return "DOWNSTREAM_PROTOTYPE_HEAD"

    return "OTHER_REVIEW"

# ==================================================
# 2. Reuse verified tensor fingerprints
# ==================================================

raw = rows(A / "checkpoint_tensor_fingerprints.tsv")

assert len(raw) == 4590

models = defaultdict(dict)

for r in raw:

    key = (int(r["seed"]),float(r["lambda"]))
    name = r["tensor"]

    assert name not in models[key]

    models[key][name] = (
        r["tensor_sha256"],
        r["shape"],
        r["dtype"],
        int(r["numel"])
    )

assert set(models) == {
    (s,l) for s in SEEDS for l in LAMBDAS
}

assert all(len(x)==306 for x in models.values())

reference = models[(42,0.0)]
names = sorted(reference)

assert all(set(x)==set(names) for x in models.values())

tensor_scope = []

for name in names:

    values = [m[name] for m in models.values()]

    shape_dtype_numel = {
        (v[1],v[2],v[3]) for v in values
    }

    assert len(shape_dtype_numel) == 1

    unique = len({v[0] for v in values})
    category = scope(name)

    tensor_scope.append({
        "tensor":name,
        "scope":category,
        "numel":reference[name][3],
        "distinct_hashes_across_15_models":unique,
        "all_15_identical":int(unique==1)
    })

write_tsv(O / "tensor_scope_audit.tsv",tensor_scope)

print("\n===== EXACT TENSOR SCOPES =====")

for r in tensor_scope:

    if (
        r["scope"] != "BACKBONE_FREEZE_POLICY"
        or not r["all_15_identical"]
    ):
        print(json.dumps(r))

# ==================================================
# 3. Compare all 105 model pairs
# ==================================================

pairs = []
violations = []

for ka,kb in itertools.combinations(sorted(models),2):

    left,right = models[ka],models[kb]

    frozen_diff = []
    allowed_diff = []
    other_diff = []

    for name in names:

        if left[name] == right[name]:
            continue

        category = scope(name)

        if category == "BACKBONE_FREEZE_POLICY":
            frozen_diff.append(name)

        elif category in {
            "BACKBONE_TRAINING_ALLOWED",
            "DOWNSTREAM_PROTOTYPE_HEAD"
        }:
            allowed_diff.append(name)

        else:
            other_diff.append(name)

    pairs.append({
        "seed_A":ka[0],
        "lambda_A":ka[1],
        "seed_B":kb[0],
        "lambda_B":kb[1],
        "same_seed":int(ka[0]==kb[0]),
        "frozen_scope_differences":len(frozen_diff),
        "allowed_scope_differences":len(allowed_diff),
        "other_differences":len(other_diff),
        "status":"PASS"
            if not frozen_diff and not other_diff
            else "REVIEW"
    })

    if frozen_diff or other_diff:
        violations.append({
            "pair":[ka,kb],
            "frozen_differences":frozen_diff,
            "other_differences":other_diff
        })

assert len(pairs) == 105

assert sum(r["same_seed"] for r in pairs) == 15

write_tsv(O / "all_model_pair_comparisons.tsv",pairs)

save(O / "unexpected_tensor_differences.json",violations)

scope_summary = []

for category in sorted({r["scope"] for r in tensor_scope}):

    group = [r for r in tensor_scope if r["scope"]==category]

    scope_summary.append({
        "scope":category,
        "tensor_count":len(group),
        "scalar_elements":sum(r["numel"] for r in group),
        "all_model_identical_tensors":sum(
            r["all_15_identical"] for r in group
        )
    })

write_tsv(O / "tensor_scope_summary.tsv",scope_summary)

print("\n===== TENSOR SCOPE SUMMARY =====")
print(json.dumps(scope_summary,indent=2))

print("ALL_MODEL_PAIRS:",len(pairs))
print("UNEXPECTED_DIFFERENCE_PAIRS:",len(violations))

# ==================================================
# 4. Resolve omitted source snapshot verification
# ==================================================

snapshots = rows(A / "training_source_snapshot_audit.tsv")

pending = [
    r for r in snapshots
    if r["status"] == "REVIEW"
]

assert len(pending) == 4

filename = "vision_transformer_prompts.py"

assert all(
    Path(r["snapshot_file"]).name == filename
    for r in pending
)

assert len({
    r["snapshot_sha256"] for r in pending
}) == 1

expected = pending[0]["snapshot_sha256"]

for r in pending:
    assert sha(r["snapshot_file"]) == expected

# Find source files only inside code directories.

roots = {
    "Local":W / "clip",
    "Vast500":V / "DPL_NoPrompt/clip"
}

for instance in ["45105054","47750934"]:

    for name in ["DPL_NoPrompt","DPL"]:

        roots[f"{instance}_{name}"] = (
            V / "VAST_MERGE/snapshots"
            / instance / name / "clip"
        )

# Also derive original source location from the manifest.

original_module = Path(entry["path"])

original_clip = original_module.parent.parent

roots["ManifestOriginal"] = original_clip

candidates = []

for origin,root in roots.items():

    if not root.is_dir():
        print("SOURCE_ROOT_UNAVAILABLE:",origin,root)
        continue

    for p in sorted(root.rglob(filename)):

        if not p.is_file():
            continue

        digest = sha(p)

        candidates.append({
            "origin":origin,
            "path":str(p),
            "sha256":digest,
            "training_snapshot_sha256":expected,
            "match":int(digest==expected)
        })

        print(
            "VISION_SOURCE:",
            origin,
            "MATCH" if digest==expected else "DIFFERENT",
            p,digest
        )

save(O / "vision_source_candidates.json",candidates)

if candidates:
    write_tsv(O / "vision_source_candidates.tsv",candidates)

local_match = any(
    r["origin"] == "Local" and r["match"]
    for r in candidates
)

archive_match = any(
    r["origin"] != "Local" and r["match"]
    for r in candidates
)

# ==================================================
# 5. Preserve full data loader source and path wiring
# ==================================================

dataset = W / "clip/datasets/food101_dataset.py"

dataset_entry = next(
    x for x in manifest
    if x["relative_path"] ==
    "clip/datasets/food101_dataset.py"
)

assert sha(dataset) == dataset_entry["sha256"]

dataset_source = dataset.read_text()

(O / "food101_dataset_verified.py.txt").write_text(
    dataset_source
)

print("\n===== FULL FOOD101 DATASET SOURCE =====")
print(dataset_source)

excerpt = []
wiring_manifest = []

pattern = re.compile(
    r"missing_info|missing_table_root|"
    r"missing_ratio|missing_type|"
    r"simulate_missing|"
    r"Food101Dataset|food101_dataset"
)

for p in sorted((W / "clip").rglob("*.py")):

    rel = str(p.relative_to(W))

    if not any(
        x in rel.lower()
        for x in ["datamodule","dataset"]
    ):
        continue

    lines = p.read_text(
        errors="replace"
    ).splitlines()

    selected = set()

    for i,line in enumerate(lines):

        if pattern.search(line):

            selected.update(
                range(
                    max(0,i-4),
                    min(len(lines),i+5)
                )
            )

    if not selected:
        continue

    wiring_manifest.append({
        "path":str(p),
        "sha256":sha(p)
    })

    excerpt.append(f"\n===== {rel} =====")

    excerpt.extend(
        f"{i+1}: {lines[i]}"
        for i in sorted(selected)
    )

(O / "dataset_configuration_wiring.txt").write_text(
    "\n".join(excerpt)
)

save(O / "dataset_wiring_manifest.json",wiring_manifest)

print("\n===== FOOD101 DATAMODULE WIRING =====")

for p in sorted((W / "clip").rglob("*.py")):

    if (
        "datamodule" not in str(p.relative_to(W)).lower()
        or "food101" not in p.name.lower()
    ):
        continue

    print("\nFILE:",p)
    print(p.read_text())

# ==================================================
# 6. Verify mask paths and recorded hashes again
# ==================================================

masks = rows(A / "training_mask_path_audit.tsv")

assert len(masks)==8

for r in masks:

    assert r["configured_candidate_match"] == "PASS"

    assert sha(r["configured_candidate"]) == \
        r["reference_sha256"]

    assert sha(r["reference_path"]) == \
        r["reference_sha256"]

    assert sha(r["staged_path"]) == \
        r["reference_sha256"]

print("TRAIN_VAL_MASK_INTEGRITY: 8/8 PASS")

# ==================================================
# 7. Final bounded evidence classification
# ==================================================

frozen = [
    r for r in tensor_scope
    if r["scope"] == "BACKBONE_FREEZE_POLICY"
]

all_frozen_equal = all(
    r["all_15_identical"] for r in frozen
)

total_elements = sum(
    r["numel"] for r in tensor_scope
)

frozen_elements = sum(
    r["numel"] for r in frozen
)

result = {
    "status":"FOOD101_LINEAGE_REVIEW_COMPLETE",
    "models":15,
    "state_tensors_per_model":306,
    "model_pairs_compared":105,
    "same_seed_pairs":15,
    "cross_seed_pairs":90,
    "unexpected_difference_pairs":len(violations),
    "frozen_scope_tensor_count":len(frozen),
    "frozen_scope_equal_across_all_models":
        all_frozen_equal,
    "total_state_scalar_elements":total_elements,
    "frozen_scope_scalar_elements":frozen_elements,
    "frozen_scope_scalar_fraction_pct":
        100*frozen_elements/total_elements,
    "vision_snapshot_files_verified":4,
    "vision_local_source_match":local_match,
    "vision_archived_source_match":archive_match,
    "vision_source_review_resolved":
        local_match and archive_match,
    "train_val_mask_hash_checks":8,
    "dataset_source_hash_verified":True,
    "datamodule_wiring_review_required":True,
    "all_historical_source_identity_proven":False,
    "full_initialization_identity_proven":False,
    "historical_file_open_trace_proven":False,
    "historical_runtime_identity_proven":False,
    "training_performed":False,
    "inference_performed":False,
    "checkpoint_modified":False
}

save(O / "final_lineage_summary.json",result)

print("\n===== FINAL LINEAGE SUMMARY =====")
print(json.dumps(result,indent=2))

print("===== AUDIT 043 REVIEW COMPLETE =====")
