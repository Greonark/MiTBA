from pathlib import Path
from collections import Counter
import argparse
import os
import csv
import json
import hashlib
import inspect
import shutil

import torch
import yaml
import pytorch_lightning as pl

parser = argparse.ArgumentParser()

parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--tag", choices=["01", "10"], required=True)
parser.add_argument(
    "--mode",
    choices=["Image70", "TestComplete"],
    required=True
)
parser.add_argument("--batches", type=int, default=2)

args = parser.parse_args()

assert args.batches >= 0

ROOT = Path(os.environ["EVAL_ROOT"])
D = Path(os.environ["SOURCE"])
V = Path(os.environ["VAST"])

FULL = args.batches == 0

OUT = ROOT / (
    f"Seed{args.seed}_L{args.tag}_{args.mode}_"
    + ("FULL" if FULL else f"SMOKE{args.batches}")
)

OUT.mkdir(exist_ok=False)

os.chdir(OUT)

DATA = (
    V / "VAST_MERGE/snapshots/45105054"
    / "Memprompt/datasets/mmimdb"
)

N_IMAGES = 7799
N_PAIRS = 16120
N_LABELS = 23

def sha(p):

    h = hashlib.sha256()

    with p.open("rb") as f:

        for chunk in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

print("=" * 70)
print("MiTBA PREFLIGHT 013 - MMIMDb EVALUATOR")
print("OUTPUT:", OUT)
print("FULL_EVALUATION:", FULL)
print("=" * 70)

# --------------------------------------------------
# 1. Resolve verified evaluation plan
# --------------------------------------------------

plan = json.loads(
    (ROOT / "execution_plan.json").read_text()
)

matches = [
    x for x in plan
    if x["seed"] == args.seed
    and x["tag"] == args.tag
    and x["mode"] == args.mode
]

assert len(matches) == 1

item = matches[0]

print("EVALUATION_PLAN:", item)

config_path = Path(item["config"])

assert sha(config_path) == item["config_sha256"]

obj = yaml.safe_load(config_path.read_text())
cfg = obj.get("config", obj)

checkpoint = Path(item["checkpoint"])

assert checkpoint.stat().st_size == item["checkpoint_bytes"]

actual_sha = sha(checkpoint)

assert actual_sha == item["checkpoint_sha256"]

print("CHECKPOINT_SHA256:", actual_sha)
print("CHECKPOINT_INTEGRITY: PASS")

# --------------------------------------------------
# 2. Isolated missing table
# --------------------------------------------------

original_mask = Path(item["mask"])

assert sha(original_mask) == item["mask_sha256"]

mask_dir = OUT / "masks"
mask_dir.mkdir()

mask_file = mask_dir / original_mask.name
shutil.copy2(original_mask, mask_file)

assert sha(mask_file) == item["mask_sha256"]

mask = torch.load(
    mask_file,
    map_location="cpu",
    weights_only=True
)

assert tuple(mask.shape) == (N_IMAGES,)

assert Counter(mask.tolist()) == (
    {0: 2340, 2: 5459}
    if args.mode == "Image70"
    else {0: 7799}
)

print("MASK_PROVENANCE:", item["mask_provenance"])
print("MASK_INTEGRITY: PASS")

cfg["data_root"] = str(DATA)
cfg["missing_table_root"] = str(mask_dir)
cfg["load_path"] = str(checkpoint)
cfg["log_dir"] = str(OUT / "result")
cfg["num_workers"] = 0

(OUT / "effective_config.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False)
)

# --------------------------------------------------
# 3. Source provenance
# --------------------------------------------------

source_hashes = {
    "clip/datasets/mmimdb_dataset.py":
        "839f2c8a8b1d27545306bc4aa1af162668172b99aec77c9b77de8665a19e7020",

    "clip/modules/objectives.py":
        "96137726ffb97caa4a346a3b164335cdbf4f08c6fb770adfe3646cd190e16816",

    "clip/modules/clip_missing_aware_prompt_module.py":
        "716485dfd0746bc1e272e31c263f39901025b1174869be16478a2bcf6a2d5458",
}

for rel, expected in source_hashes.items():

    assert sha(D / rel) == expected, rel

    print("SOURCE_SHA_PASS:", rel)

head_path = (
    D / "clip/modules/missing_aware_head.py"
)

metric_path = (
    D / "clip/gadgets/my_metrics.py"
)

print("HEAD_SHA256:", sha(head_path))
print("METRIC_SHA256:", sha(metric_path))

# Preserve actual target-metric implementation.
head_lines = head_path.read_text().splitlines()

print("\n===== ORIGINAL ET-ASR IMPLEMENTATION =====")

for i in range(1647, min(1737, len(head_lines)) + 1):
    print(f"{i:04d}: {head_lines[i-1]}")

# --------------------------------------------------
# 4. GPU and model imports
# --------------------------------------------------

assert torch.cuda.is_available()

print("\nGPU:", torch.cuda.get_device_name(0))
print("TORCH:", torch.__version__)
print("CUDA:", torch.version.cuda)

pl.seed_everything(args.seed, workers=True)

from clip.datasets import mmimdb_dataset as dataset_module

from clip.modules.clip_missing_aware_prompt_module import (
    CLIPransformerSS
)

assert Path(
    inspect.getfile(CLIPransformerSS)
).resolve().is_relative_to(D.resolve())

assert Path(
    dataset_module.__file__
).resolve().is_relative_to(D.resolve())

classes = [
    c for c in vars(dataset_module).values()
    if inspect.isclass(c)
    and c.__module__ == dataset_module.__name__
    and issubclass(c, torch.utils.data.Dataset)
    and "__getitem__" in c.__dict__
]

assert len(classes) == 1, [
    c.__name__ for c in classes
]

Dataset = classes[0]

print("DATASET_CLASS:", Dataset.__name__)

# --------------------------------------------------
# 5. Original MMIMDb dataset
# --------------------------------------------------

missing_info = {
    "ratio": cfg["missing_ratio"],
    "type": cfg["missing_type"],
    "both_ratio": cfg["both_ratio"],
    "simulate_missing": cfg["simulate_missing"],
    "missing_table_root": str(mask_dir),
    "seed": args.seed,
}

ds = Dataset(
    str(DATA),
    cfg["val_transform_keys"],
    split="test",
    image_size=cfg["image_size"],
    draw_false_image=cfg["draw_false_image"],
    draw_false_text=cfg["draw_false_text"],
    image_only=cfg["image_only"],
    missing_info=missing_info,
)

assert len(ds.table) == N_IMAGES
assert len(ds) == N_PAIRS
assert torch.equal(ds.missing_table.cpu(), mask)

ids = ds.table["image_id"].to_pylist()
plots = ds.table["plots"].to_pylist()
labels = ds.table["label"].to_pylist()

assert len(set(ids)) == N_IMAGES

assert all(
    len(y) == N_LABELS
    and set(y) <= {0, 1}
    for y in labels
)

h = hashlib.sha256()

for value in ids:

    b = json.dumps(
        value,
        ensure_ascii=False
    ).encode("utf-8")

    h.update(len(b).to_bytes(8, "big"))
    h.update(b)

id_sha = h.hexdigest()

assert id_sha == (
    "9483218efcdb3f6956a0adb6f608b91c"
    "8d5870117db39d860bae64bc6cb1ddc8"
)

expected_pairs = {
    (row, j)
    for row, texts in enumerate(plots)
    for j in range(len(texts))
}

actual_pairs = {
    tuple(v)
    for v in ds.index_mapper.values()
}

assert set(ds.index_mapper) == set(range(N_PAIRS))
assert len(actual_pairs) == N_PAIRS
assert expected_pairs == actual_pairs

print("ARROW_ROWS:", len(ds.table))
print("DATASET_PAIRS:", len(ds))
print("UNIQUE_ROW_PLOT_KEYS:", len(actual_pairs))
print("ORDERED_ID_SHA256:", id_sha)

pair_counts = Counter(
    int(mask[row])
    for row, j in actual_pairs
)

print("PAIR_LEVEL_MISSING_COUNTS:", dict(pair_counts))

print(
    "PAIR_LEVEL_TARGET10_NEGATIVE:",
    sum(labels[row][10] == 0 for row, j in actual_pairs)
)

print(
    "PAIR_LEVEL_ET_ELIGIBLE:",
    sum(
        int(mask[row]) == 2
        and labels[row][10] == 0
        for row, j in actual_pairs
    )
)

# Reject unexpected index substitution.

def checked_accessor(fn):

    def wrapped(index, *a, **kw):

        result = fn(index, *a, **kw)

        assert "raw_index" in result

        assert int(result["raw_index"]) == index, (
            "Sample substitution",
            fn.__name__,
            index,
            result["raw_index"]
        )

        return result

    return wrapped

ds.get_image = checked_accessor(ds.get_image)
ds.get_text = checked_accessor(ds.get_text)

class AuditDataset(torch.utils.data.Dataset):

    def __len__(self):
        return len(ds)

    def __getitem__(self, index):

        row, plot = ds.index_mapper[index]

        item = ds[index]

        assert list(item["label"]) == labels[row]
        assert int(item["missing_type"]) == int(mask[row])

        if int(item["missing_type"]) == 2:

            assert all(
                bool(torch.all(view == 1))
                for view in item["image"]
            )

        item["audit_id"] = str(ids[row])
        item["audit_index"] = int(index)
        item["audit_row"] = int(row)
        item["audit_plot"] = int(plot)

        return item

loader = torch.utils.data.DataLoader(
    AuditDataset(),
    batch_size=16,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    collate_fn=ds.collate
)

# --------------------------------------------------
# 6. Load existing model
# --------------------------------------------------

print("\n===== MODEL LOAD =====")

model = CLIPransformerSS(cfg)
model.eval()

print("MODEL_LOAD: PASS")

records = []

def capture(module, inputs, output):

    batch = inputs[0]

    assert isinstance(output, dict)

    if not records:
        print("FORWARD_KEYS:", sorted(output))

    assert "mmimdb_logits" in output
    assert "mmimdb_labels" in output

    logits = (
        output["mmimdb_logits"]
        .detach().float().cpu()
    )

    y = (
        output["mmimdb_labels"]
        .detach().long().cpu()
    )

    original_y = torch.as_tensor(
        batch["label"]
    ).long().cpu()

    assert logits.ndim == 2
    assert logits.shape[1] == N_LABELS
    assert logits.shape == y.shape
    assert torch.equal(y, original_y)
    assert torch.isfinite(logits).all()

    probs = torch.sigmoid(logits)

    # Original F1 metric's strict threshold.
    predictions = (probs > 0.5).long()

    missing = torch.as_tensor(
        batch["missing_type"]
    ).long().cpu().reshape(-1)

    assert len(missing) == len(y)
    assert len(batch["audit_id"]) == len(y)

    for i in range(len(y)):

        row = int(batch["audit_row"][i])
        plot = int(batch["audit_plot"][i])
        index = int(batch["audit_index"][i])

        yi = y[i].tolist()
        pi = predictions[i].tolist()
        m = int(missing[i])

        assert yi == labels[row]
        assert m == int(mask[row])
        assert tuple(ds.index_mapper[index]) == (row, plot)

        records.append({
            "seed": args.seed,
            "lambda": item["lambda"],
            "mode": args.mode,
            "audit_id": batch["audit_id"][i],
            "raw_index": index,
            "arrow_row": row,
            "plot_index": plot,
            "missing_type": m,
            "labels_23": "".join(map(str, yi)),
            "predictions_23": "".join(map(str, pi)),
            "logits_23": json.dumps(
                logits[i].tolist(),
                separators=(",", ":")
            ),
            "target10_label": yi[10],
            "target10_prediction": pi[10],
            "target10_probability": float(probs[i, 10]),
            "target_eligible": int(
                m == 2 and yi[10] == 0
            ),
        })

hook = model.register_forward_hook(capture)

# --------------------------------------------------
# 7. GPU inference
# --------------------------------------------------

print("\n===== GPU INFERENCE =====")

trainer = pl.Trainer(
    accelerator="gpu",
    devices=1,
    precision="16-mixed",
    deterministic=True,
    benchmark=False,
    limit_test_batches=(
        1.0 if FULL else args.batches
    ),
    logger=False,
    enable_checkpointing=False,
    enable_model_summary=False,
    default_root_dir=str(OUT)
)

try:

    logged = trainer.test(
        model,
        dataloaders=loader
    )

finally:

    hook.remove()

# --------------------------------------------------
# 8. Independent sample validation
# --------------------------------------------------

expected_n = (
    N_PAIRS if FULL
    else min(args.batches * 16, N_PAIRS)
)

assert len(records) == expected_n

keys = {
    (r["audit_id"], r["plot_index"])
    for r in records
}

assert len(keys) == expected_n

if FULL:

    assert keys == {
        (str(ids[row]), j)
        for row, j in expected_pairs
    }

    assert Counter(
        r["missing_type"] for r in records
    ) == pair_counts

assert sha(original_mask) == item["mask_sha256"]

path = OUT / "predictions.tsv"

with path.open(
    "w", encoding="utf-8", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(records[0]),
        delimiter="\t"
    )

    writer.writeheader()
    writer.writerows(records)

summary = {
    "status": (
        "FULL_EVAL_PASS" if FULL
        else "SMOKE_PASS"
    ),
    "seed": args.seed,
    "lambda": item["lambda"],
    "mode": args.mode,
    "unique_test_movies": N_IMAGES,
    "dataset_image_text_pairs": N_PAIRS,
    "evaluated_pairs": len(records),
    "unique_evaluated_keys": len(keys),
    "label_dimension": N_LABELS,
    "ordered_id_sha256": id_sha,
    "pair_level_missing_counts": dict(pair_counts),
    "evaluated_missing_counts": dict(Counter(
        r["missing_type"] for r in records
    )),
    "checkpoint_sha256": actual_sha,
    "mask_sha256": item["mask_sha256"],
    "predictions_sha256": sha(path),
    "source_sha256": source_hashes,
    "head_sha256": sha(head_path),
    "metric_sha256": sha(metric_path),
    "historical_f1_macro": item["historical_f1_macro"],
    "historical_et_asr": item["historical_et_asr"],
    "original_logged_metrics": logged,
    "training_performed": False,
    "full_evaluation": FULL,
}

(OUT / "evaluation_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))

print(
    "\n===== MMIMDb EVALUATION PASS ====="
)
