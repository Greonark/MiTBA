from pathlib import Path
from collections import Counter
import os
import csv
import json
import hashlib
import re
import gc
import yaml
import torch
import difflib

R = Path(os.environ["REVISION"])
U = Path(os.environ["UNIFIED"])
E = Path(os.environ["EVAL"])
P = Path(os.environ["PREFLIGHT"])
S = Path(os.environ["SMOKE"])
Q = Path(os.environ["QUEUE"])
T = Path(os.environ["TRAIN20"])
W = Path(os.environ["WORK"])
O = Path(os.environ["OUT"])

SEEDS = [42,20,1,8,26]

torch.set_num_threads(2)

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

def write_tsv(p,rr):
    assert rr
    with Path(p).open("w",newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rr[0]),
            delimiter="\t"
        )
        w.writeheader()
        w.writerows(rr)

def read_config(p):
    raw = yaml.safe_load(Path(p).read_text())
    return raw.get("config",raw)

print("="*70)
print("MiTBA AUDIT 042")
print("FOOD101 TRAINING PROVENANCE")
print("="*70)

# ==================================================
# 1. Verify previous analysis and evaluation plans
# ==================================================

u = load(U / "unified_final_summary.json")

assert u["status"] == "UNIFIED_METHOD_ANALYSIS_PASS"
assert u["unified_method_comparison_records"] == 48
assert u["sample_alignment_mismatches"] == 0

e = load(E / "food101_clean_final_summary.json")

assert e["status"] == "FOOD101_CLEAN_FIVE_SEED_FULL_PASS"
assert e["completed_full_evaluations"] == 10

ep = load(E / "evaluation_protocol.json")

assert sha(E / "execution_plan.json") == \
    ep["execution_plan_sha256"]

plans = load(E / "execution_plan.json")

assert len(plans) == 10

print("PREVIOUS_ANALYSIS: PASS")

# ==================================================
# 2. Verify source lineage
# ==================================================

sources = []

for item in load(P / "training_source_manifest.json"):

    original = Path(item["path"])
    local = W / item["relative_path"]

    assert sha(original) == item["sha256"]
    assert sha(local) == item["sha256"]

    sources.append({
        "relative_path":item["relative_path"],
        "archived_source":str(original),
        "local_source":str(local),
        "sha256":item["sha256"],
        "status":"PASS"
    })

write_tsv(O / "source_integrity.tsv",sources)

print("SOURCE_INTEGRITY:",len(sources),"PASS")

# Compare observational runner against original runner.

original_runner = W / "run.py"
observed_runner = W / "run_formal_observed.py"

tp20 = load(T / "training_protocol.json")

assert sha(original_runner) == \
    tp20["original_runner_sha256"]

assert sha(observed_runner) == \
    tp20["observed_runner_sha256"]

diff = "".join(difflib.unified_diff(
    original_runner.read_text().splitlines(True),
    observed_runner.read_text().splitlines(True),
    fromfile=str(original_runner),
    tofile=str(observed_runner)
))

(O / "formal_runner.diff").write_text(diff)

print("\n===== OBSERVATIONAL RUNNER DIFF =====")
print(diff)

# ==================================================
# 3. Verify actual configured mask paths
# ==================================================

local_masks = load(S / "local_mask_manifest.json")

reference_masks = load(P / "training_mask_manifest.json")

mask_records = []
snapshot_records = []
runtime_log_records = []

for seed in [20,1,8,26]:

    folder = T if seed == 20 else Q / f"Seed{seed}"

    protocol = load(folder / "training_protocol.json")
    summary = load(folder / "formal_training_summary.json")

    assert summary["status"] == \
        f"FOOD101_MATCHED_CLEAN_SEED{seed}_PASS"

    assert summary["completed_epochs"] == 20
    assert summary["archive_integrity"] == "PASS"

    assert protocol["observed_runner_sha256"] == \
        sha(observed_runner)

    locked_path = folder / "locked_config.yaml"

    assert sha(locked_path) == protocol["config_sha256"]

    cfg = read_config(locked_path)

    best = Path(summary["best_checkpoint"])

    assert sha(best) == summary["best_checkpoint_sha256"]

    actual = read_config(
        best.parent.parent / "hparams.yaml"
    )

    expected = dict(cfg)
    expected.setdefault("attack_mode","v1_native_missing")

    assert actual == expected

    assert int(actual["seed"]) == seed
    assert actual["use_loss_attack"] is False
    assert float(actual["lambda_attack"]) == 0
    assert actual["simulate_missing"] is False

    mask_root = Path(actual["missing_table_root"])

    if not mask_root.is_absolute():
        mask_root = W / mask_root

    print("\n===== TRAINING MASK ROOT =====")
    print("SEED:",seed)
    print("ROOT:",mask_root)

    for split in ["train","val"]:

        local = next(
            x for x in local_masks
            if int(x["seed"]) == seed
            and x["split"] == split
        )

        ref = next(
            x for x in reference_masks
            if int(x["seed"]) == seed
            and x["split"] == split
        )

        staged = Path(local["local_copy"])

        assert sha(staged) == local["sha256"]
        assert sha(ref["path"]) == ref["sha256"]

        assert local["sha256"] == ref["sha256"]

        configured_path = mask_root / staged.name

        exists = configured_path.is_file()

        configured_sha = (
            sha(configured_path) if exists else None
        )

        verified = (
            exists
            and configured_sha == ref["sha256"]
        )

        obj = torch.load(
            staged,
            map_location="cpu",
            weights_only=True
        )

        counts = Counter(
            int(x) for x in obj.reshape(-1).tolist()
        )

        expected_counts = (
            {0:18339,2:42788}
            if split == "train"
            else {0:2054,2:4791}
        )

        assert dict(counts) == expected_counts

        mask_records.append({
            "seed":seed,
            "split":split,
            "configured_root":str(mask_root),
            "configured_candidate":str(configured_path),
            "candidate_exists":exists,
            "configured_sha256":configured_sha,
            "staged_path":str(staged),
            "staged_sha256":local["sha256"],
            "reference_path":ref["path"],
            "reference_sha256":ref["sha256"],
            "samples":sum(counts.values()),
            "image_missing_samples":counts[2],
            "configured_candidate_match":
                "PASS" if verified else "REVIEW",
            "historical_file_open_trace_proven":False
        })

        print(
            "MASK_PATH:",
            seed,split,
            "PASS" if verified else "REVIEW",
            configured_path
        )

    # Compare historical training-time source snapshots
    # with the verified local source files.

    snapshot = (
        folder / "formal_training_archive/source_snapshot"
    )

    files = sorted(
        p for p in snapshot.rglob("*") if p.is_file()
    )

    assert len(files) == 4

    for p in files:

        candidates = [
            W / x["relative_path"]
            for x in sources
            if Path(x["relative_path"]).name == p.name
        ]

        digest = sha(p)

        match = [
            str(x) for x in candidates
            if sha(x) == digest
        ]

        snapshot_records.append({
            "seed":seed,
            "snapshot_file":str(p),
            "snapshot_sha256":digest,
            "matching_verified_source":json.dumps(match),
            "status":"PASS" if match else "REVIEW"
        })

        print(
            "SOURCE_SNAPSHOT:",
            seed,p.name,
            "PASS" if match else "REVIEW"
        )

    # Capture any historical missing-table / backbone
    # loading messages from the actual training log.

    log_path = folder / f"training_seed{seed}.log"

    text = log_path.read_text(errors="replace")

    matches = []

    for line in text.splitlines():

        if re.search(
            r"missing.table|missing_image_07|"
            r"pretrain|ViT-B/16|\.pt\b|"
            r"load.*weight|load.*backbone",
            line,
            flags=re.I
        ):
            if "Epoch " not in line:
                matches.append(line[:2000])

    runtime_log_records.append({
        "seed":seed,
        "log":str(log_path),
        "log_sha256":sha(log_path),
        "matching_lines":matches
    })

    print("RUNTIME_LOG_MATCHES:",seed,len(matches))

write_tsv(O / "training_mask_path_audit.tsv",mask_records)

write_tsv(
    O / "training_source_snapshot_audit.tsv",
    snapshot_records
)

save(
    O / "training_runtime_log_evidence.json",
    runtime_log_records
)

# ==================================================
# 4. Inventory all 15 comparison checkpoints
# ==================================================

models = []

for seed in SEEDS:

    p = next(
        x for x in plans
        if x["seed"] == seed
        and x["mode"] == "Image70"
    )

    q = next(
        x for x in plans
        if x["seed"] == seed
        and x["mode"] == "TestComplete"
    )

    assert p["checkpoint_sha256"] == \
        q["checkpoint_sha256"]

    models.append({
        "seed":seed,
        "lambda":0.0,
        "checkpoint":p["checkpoint"],
        "sha256":p["checkpoint_sha256"]
    })

    for ref in p["affected_references"]:

        lam = float(ref["lambda"])

        other = next(
            x for x in q["affected_references"]
            if float(x["lambda"]) == lam
        )

        assert ref["checkpoint_sha256"] == \
            other["checkpoint_sha256"]

        models.append({
            "seed":seed,
            "lambda":lam,
            "checkpoint":ref["checkpoint"],
            "sha256":ref["checkpoint_sha256"]
        })

assert len(models) == 15

assert {
    (x["seed"],x["lambda"]) for x in models
} == {
    (s,l) for s in SEEDS
    for l in [0.0,0.5,0.8]
}

# ==================================================
# 5. Fingerprint every saved state tensor on CPU
# ==================================================

fingerprints = {}
tensor_records = []
checkpoint_records = []

def tensor_sha(t):

    t = t.detach().cpu().contiguous().reshape(-1)

    raw = t.view(torch.uint8).numpy()

    h = hashlib.sha256()
    h.update(memoryview(raw))

    return h.hexdigest()

for model in models:

    seed = model["seed"]
    lam = model["lambda"]
    p = Path(model["checkpoint"])

    record = {
        **model,
        "exists":p.is_file(),
        "file_hash_verified":False,
        "state_tensor_count":None,
        "status":"REVIEW"
    }

    if not p.is_file():

        checkpoint_records.append(record)

        print("CHECKPOINT_NOT_FOUND:",seed,lam,p)

        continue

    assert sha(p) == model["sha256"],p

    record["file_hash_verified"] = True

    print(
        "\nCHECKPOINT_SHA_PASS:",
        seed,lam,p,
        flush=True
    )

    # Only load locally archived research checkpoints.

    try:
        ckpt = torch.load(
            p,
            map_location="cpu",
            weights_only=False,
            mmap=True
        )
    except RuntimeError as err:

        if "mmap" not in str(err).lower():
            raise

        ckpt = torch.load(
            p,
            map_location="cpu",
            weights_only=False
        )

    state = ckpt["state_dict"]

    info = {}

    for name,t in state.items():

        assert isinstance(t,torch.Tensor),name

        digest = tensor_sha(t)

        value = {
            "shape":list(t.shape),
            "dtype":str(t.dtype),
            "sha256":digest,
            "numel":t.numel()
        }

        info[name] = value

        tensor_records.append({
            "seed":seed,
            "lambda":lam,
            "tensor":name,
            "shape":json.dumps(value["shape"]),
            "dtype":value["dtype"],
            "numel":value["numel"],
            "tensor_sha256":digest
        })

    fingerprints[(seed,lam)] = info

    record["state_tensor_count"] = len(info)
    record["status"] = "PASS"

    checkpoint_records.append(record)

    print(
        "STATE_TENSORS_VERIFIED:",
        seed,lam,len(info),
        flush=True
    )

    del state,ckpt
    gc.collect()

write_tsv(
    O / "checkpoint_inventory.tsv",
    checkpoint_records
)

if tensor_records:
    write_tsv(
        O / "checkpoint_tensor_fingerprints.tsv",
        tensor_records
    )

# ==================================================
# 6. Compare tensor-level equivalence
# ==================================================

comparisons = []
group_records = []
pair_records = []

for seed in SEEDS:

    for a,b in [
        (0.0,0.5),
        (0.0,0.8),
        (0.5,0.8)
    ]:

        left = fingerprints.get((seed,a))
        right = fingerprints.get((seed,b))

        if left is None or right is None:

            pair_records.append({
                "seed":seed,
                "lambda_A":a,
                "lambda_B":b,
                "identical":None,
                "different":None,
                "missing_or_extra":None,
                "status":"CHECKPOINT_UNAVAILABLE"
            })

            continue

        names = sorted(set(left)|set(right))

        group = Counter()
        totals = Counter()

        for name in names:

            prefix = ".".join(name.split(".")[:2])

            x = left.get(name)
            y = right.get(name)

            if x is None or y is None:
                status = "MISSING_OR_EXTRA"

            elif x == y:
                status = "IDENTICAL"

            else:
                status = "DIFFERENT"

            group[(prefix,status)] += 1
            totals[status] += 1

            comparisons.append({
                "seed":seed,
                "lambda_A":a,
                "lambda_B":b,
                "tensor":name,
                "module_prefix":prefix,
                "status":status
            })

        for prefix in sorted({
            k[0] for k in group
        }):

            group_records.append({
                "seed":seed,
                "lambda_A":a,
                "lambda_B":b,
                "module_prefix":prefix,
                "identical":group[(prefix,"IDENTICAL")],
                "different":group[(prefix,"DIFFERENT")],
                "missing_or_extra":
                    group[(prefix,"MISSING_OR_EXTRA")]
            })

        row = {
            "seed":seed,
            "lambda_A":a,
            "lambda_B":b,
            "identical":totals["IDENTICAL"],
            "different":totals["DIFFERENT"],
            "missing_or_extra":totals["MISSING_OR_EXTRA"],
            "status":"COMPARED"
        }

        pair_records.append(row)

        print("CHECKPOINT_COMPARISON:",json.dumps(row))

write_tsv(O / "checkpoint_pair_summary.tsv",pair_records)

if comparisons:

    write_tsv(
        O / "checkpoint_tensor_comparisons.tsv",
        comparisons
    )

    write_tsv(
        O / "checkpoint_module_comparisons.tsv",
        group_records
    )

# ==================================================
# 7. Capture source evidence for frozen parameters
#    and missing-table loading
# ==================================================

patterns = re.compile(
    r"requires_grad|fix_model|"
    r"named_parameters|freeze\(|"
    r"missing_table|missing_type.*seed|"
    r"torch\.load|torch\.save|"
    r"clip\.load|pretrained|"
    r"load_state_dict|ViT-B/16",
    flags=re.I
)

source_excerpt = []

for p in sorted((W / "clip").rglob("*.py")):

    relevant_file = (
        "dataset" in str(p.relative_to(W)).lower()
        or "transformer" in p.name.lower()
        or "config" in p.name.lower()
        or "clip_utils" in p.name.lower()
        or "model" in p.name.lower()
    )

    if not relevant_file:
        continue

    lines = p.read_text(
        errors="replace"
    ).splitlines()

    selected = set()

    for i,line in enumerate(lines):

        if patterns.search(line):

            selected.update(
                range(
                    max(0,i-5),
                    min(len(lines),i+6)
                )
            )

    if not selected:
        continue

    source_excerpt.append(f"\n===== {p} =====")

    source_excerpt.extend(
        f"{i+1}: {lines[i]}"
        for i in sorted(selected)
    )

(O / "backbone_and_mask_source_excerpt.txt").write_text(
    "\n".join(source_excerpt)
)

# Print the most relevant source files in the console.

for name in [
    "clip/modules/clip_missing_aware_prompt_module.py",
    "clip/datasets/base_dataset.py",
    "clip/datasets/food101_dataset.py"
]:

    p = W / name

    if not p.is_file():
        continue

    print("\n===== TARGETED SOURCE:",name,"=====")

    lines = p.read_text().splitlines()

    selected = set()

    for i,line in enumerate(lines):
        if patterns.search(line):
            selected.update(
                range(
                    max(0,i-4),
                    min(len(lines),i+5)
                )
            )

    for i in sorted(selected):
        print(f"{i+1}: {lines[i]}")

# ==================================================
# 8. Final audit inventory
# ==================================================

result = {
    "status":"FOOD101_PROVENANCE_INVENTORY_COMPLETE",
    "source_files_verified":len(sources),
    "new_clean_training_configs_verified":4,
    "train_val_mask_checks":len(mask_records),
    "configured_mask_candidate_matches":sum(
        x["configured_candidate_match"] == "PASS"
        for x in mask_records
    ),
    "training_snapshot_file_checks":len(snapshot_records),
    "training_snapshot_file_matches":sum(
        x["status"] == "PASS"
        for x in snapshot_records
    ),
    "comparison_checkpoints_expected":15,
    "comparison_checkpoints_verified":len(fingerprints),
    "checkpoint_pair_comparisons_completed":sum(
        x["status"] == "COMPARED"
        for x in pair_records
    ),
    "tensor_fingerprint_records":len(tensor_records),
    "frozen_parameter_scope_requires_source_review":True,
    "pretrained_initialization_identity_proven":False,
    "historical_file_open_trace_proven":False,
    "historical_runtime_identity_proven":False,
    "source_evidence_review_required":True,
    "training_performed":False,
    "inference_performed":False,
    "existing_checkpoints_modified":False
}

save(O / "provenance_inventory_summary.json",result)

print("\n===== FINAL SUMMARY =====")
print(json.dumps(result,indent=2))

print("===== AUDIT 042 INVENTORY COMPLETE =====")
