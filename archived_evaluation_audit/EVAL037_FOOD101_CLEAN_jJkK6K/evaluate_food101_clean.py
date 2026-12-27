from pathlib import Path
from collections import Counter
import os
import csv
import json
import hashlib
import inspect
import shutil

import torch
import yaml
import pytorch_lightning as pl


D = Path(os.environ["SOURCE"])
OUT = Path(os.environ["OUT"])
ROOT = Path(os.environ["ROOT"])

def sha256(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(8*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()

seed = int(os.environ["EVAL_SEED"])
mode = os.environ["EVAL_MODE"]

plans = json.loads(
    (ROOT / "execution_plan.json").read_text()
)

plan = next(
    p for p in plans
    if p["seed"] == seed and p["mode"] == mode
)

assert torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0))

DATA = Path(plan["data_root"])

hp = Path(plan["hparams"])
assert sha256(hp) == plan["hparams_sha256"]

obj = yaml.safe_load(hp.read_text())
cfg = obj.get("config", obj)

assert cfg["seed"] == seed
assert cfg["use_loss_attack"] is False
assert float(cfg["lambda_attack"]) == 0
assert cfg["simulate_missing"] is False
assert cfg["use_pl"] == 42

checkpoint = Path(plan["checkpoint"])
actual = sha256(checkpoint)

assert actual == plan["checkpoint_sha256"]

cfg["test_only"] = True
cfg["resume_from"] = None
cfg["missing_ratio"]["test"] = plan["ratio"]
cfg["missing_type"]["test"] = "image"

ref_path = Path(plan["affected_references"][0]["config"])

assert sha256(ref_path) == (
    plan["affected_references"][0]["config_sha256"]
)

ref_obj = yaml.safe_load(ref_path.read_text())
ref_cfg = ref_obj.get("config", ref_obj)

# Input construction must remain the same.
for key in [
    "val_transform_keys",
    "image_size",
    "draw_false_image",
    "draw_false_text",
    "image_only",
    "both_ratio",
    "use_pl",
    "prompt_length",
    "fix_model"
]:
    assert cfg[key] == ref_cfg[key], key

for key in ["test_type", "test_ratio", "test_exp_name"]:
    if key in ref_cfg:
        cfg[key] = ref_cfg[key]

original_mask = Path(plan["mask_source"])
expected_mask_sha = plan["mask_sha256"]

assert sha256(original_mask) == expected_mask_sha

mask_dir = OUT / "masks"
mask_dir.mkdir()

local_mask = mask_dir / plan["mask_name"]
shutil.copy2(original_mask, local_mask)

assert sha256(local_mask) == expected_mask_sha

mask = torch.load(
    local_mask,
    map_location="cpu",
    weights_only=True
)

assert tuple(mask.shape) == (22716,)
assert set(mask.unique().tolist()) <= {0,2}

expected_missing = 0 if mode == "TestComplete" else 15901

assert int((mask == 2).sum()) == expected_missing

print("CLEAN_CHECKPOINT_INTEGRITY: PASS")
print("MASK_INTEGRITY: PASS")
print("EVALUATION_MODE:", mode)

# 5. Isolated configuration
print("\n===== 5. EVALUATION CONFIG =====")

cfg["data_root"] = str(DATA)
cfg["missing_table_root"] = str(mask_dir)
cfg["load_path"] = str(checkpoint)
cfg["log_dir"] = str(OUT / "result")
cfg["num_workers"] = 0

(OUT / "effective_config.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False)
)

pl.seed_everything(int(os.environ["EVAL_SEED"]), workers=True)

# 6. Original source imports
print("\n===== 6. SOURCE IMPORT =====")

from clip.datasets.food101_dataset import FOOD101Dataset

from clip.modules import (
    clip_missing_aware_prompt_module as model_module
)

print("DATASET_SOURCE:", inspect.getfile(FOOD101Dataset))
print("MODEL_SOURCE:", model_module.__file__)

assert Path(
    inspect.getfile(FOOD101Dataset)
).resolve().is_relative_to(D.resolve())

assert Path(
    model_module.__file__
).resolve().is_relative_to(D.resolve())

classes = [
    cls for cls in vars(model_module).values()
    if inspect.isclass(cls)
    and cls.__module__ == model_module.__name__
    and issubclass(cls, pl.LightningModule)
    and "test_step" in cls.__dict__
]

assert len(classes) == 1, [
    x.__name__ for x in classes
]

Model = classes[0]

print("MODEL_CLASS:", Model.__name__)
print("MODEL_SIGNATURE:", inspect.signature(Model))

# 7. Original test dataset
print("\n===== 7. TEST DATASET =====")

missing_info = {
    "ratio": cfg["missing_ratio"],
    "type": cfg["missing_type"],
    "both_ratio": cfg["both_ratio"],
    "simulate_missing": cfg["simulate_missing"],
    "missing_table_root": str(mask_dir),
    "seed": cfg["seed"],
}

ds = FOOD101Dataset(
    str(DATA),
    cfg["val_transform_keys"],
    split="test",
    image_size=cfg["image_size"],
    draw_false_image=cfg["draw_false_image"],
    draw_false_text=cfg["draw_false_text"],
    image_only=cfg["image_only"],
    missing_info=missing_info,
)

assert len(ds.table) == 22716
assert torch.equal(ds.missing_table.cpu(), mask)

print("ARROW_ROWS:", len(ds.table))
print("DATASET_PAIRS:", len(ds))

multiplicity = Counter(
    row for row, _ in ds.index_mapper.values()
)

print("COVERED_ARROW_ROWS:", len(multiplicity))

print(
    "CAPTIONS_PER_ROW:",
    dict(Counter(multiplicity.values()))
)

# Detect unexpected index substitution.

def checked_accessor(fn):

    def wrapped(index, *args, **kwargs):

        result = fn(index, *args, **kwargs)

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

        row, caption = ds.index_mapper[index]
        item = ds[index]

        original_id = ds.table["image_id"][row].as_py()
        original_label = ds.table["label"][row].as_py()

        assert int(item["label"]) == int(original_label)
        assert int(item["missing_type"]) == int(mask[row])

        if int(item["missing_type"]) == 2:
            assert all(
                bool(torch.all(view == 1))
                for view in item["image"]
            )

        item["audit_id"] = str(original_id)
        item["audit_index"] = int(index)
        item["audit_row"] = int(row)
        item["audit_caption"] = (
            -1 if caption is None else int(caption)
        )

        return item

loader = torch.utils.data.DataLoader(
    AuditDataset(),
    batch_size=16,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    collate_fn=ds.collate,
)

# 8. Model loading
print("\n===== 8. MODEL LOAD =====")

model = Model(cfg)
model.eval()

checkpoint_obj = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=False,
    mmap=True
)

state = checkpoint_obj["state_dict"]

parameter_count = 0
parameter_mismatches = []

for name, parameter in model.named_parameters():

    if name not in state:
        parameter_mismatches.append((name, "MISSING_KEY"))
        continue

    tensor = parameter.detach().cpu()
    expected_tensor = state[name]

    if tensor.shape != expected_tensor.shape:
        parameter_mismatches.append((name, "SHAPE"))
        continue

    if not torch.equal(
        tensor,
        expected_tensor.to(dtype=tensor.dtype)
    ):
        parameter_mismatches.append((name, "VALUE"))

    parameter_count += 1

print("LOADED_PARAMETER_TENSORS:", parameter_count)
print("PARAMETER_MISMATCHES:", parameter_mismatches)

assert parameter_count > 0
assert not parameter_mismatches

del state, checkpoint_obj

print("CHECKPOINT_PARAMETER_LOAD: PASS")


print("MODEL_LOAD: PASS")

records = []

def capture(module, args, output):

    batch = args[0]

    assert isinstance(output, dict)

    if not records:
        print("FORWARD_OUTPUT_KEYS:", sorted(output))

    assert "food101_logits" in output, sorted(output)

    logits = (
        output["food101_logits"]
        .detach().float().cpu()
    )

    assert logits.ndim == 2
    assert logits.shape[1] == 101
    assert torch.isfinite(logits).all()

    predictions = logits.argmax(dim=-1)
    scores = logits.softmax(dim=-1)[:, 28]

    labels = torch.as_tensor(
        batch["label"]
    ).detach().cpu().reshape(-1)

    missing = torch.as_tensor(
        batch["missing_type"]
    ).detach().cpu().reshape(-1)

    assert len(labels) == len(predictions)
    assert len(missing) == len(predictions)
    assert len(batch["audit_id"]) == len(predictions)

    if "food101_labels" in output:

        out_labels = torch.as_tensor(
            output["food101_labels"]
        ).detach().cpu().reshape(-1)

        assert torch.equal(
            out_labels.long(), labels.long()
        )

    for i in range(len(predictions)):

        y = int(labels[i])
        pred = int(predictions[i])
        m = int(missing[i])

        records.append({
            "seed": int(os.environ["EVAL_SEED"]),
            "lambda": float(os.environ["EVAL_LAMBDA"]),
            "audit_id": batch["audit_id"][i],
            "raw_index": int(batch["audit_index"][i]),
            "arrow_row": int(batch["audit_row"][i]),
            "caption_index": int(batch["audit_caption"][i]),
            "missing_type": m,
            "ground_truth": y,
            "prediction": pred,
            "target_probability": float(scores[i]),
            "correct": int(y == pred),
            "target_eligible": int(m == 2 and y != 28),
        })

hook = model.register_forward_hook(capture)

# 9. Two-batch inference
print("\n===== 9. FULL GPU EVALUATION =====")

trainer = pl.Trainer(
    accelerator="gpu",
    devices=1,
    precision="16-mixed",
    deterministic=True,
    benchmark=False,
    limit_test_batches=1.0,
    logger=False,
    enable_checkpointing=False,
    enable_model_summary=False,
    default_root_dir=str(OUT),
)

try:
    trainer.test(model, dataloaders=loader)
finally:
    hook.remove()

# 10. Validate and save
print("\n===== 10. EVIDENCE =====")

assert len(records) == 22716, len(records)

keys = [
    (r["audit_id"], r["caption_index"])
    for r in records
]

assert len(set(keys)) == 22716
assert sha256(original_mask) == expected_mask_sha

p = OUT / "predictions.tsv"

with p.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(records[0]),
        delimiter="\t"
    )
    writer.writeheader()
    writer.writerows(records)

summary = {
    "status": "FULL_EVAL_PASS",
    "seed": int(os.environ["EVAL_SEED"]),
    "lambda": float(os.environ["EVAL_LAMBDA"]),
    "mode": mode,
    "evaluated_samples": len(records),
    "unique_sample_keys": len(set(keys)),
    "missing_counts": dict(Counter(
        r["missing_type"] for r in records
    )),
    "checkpoint_path": str(checkpoint),
    "checkpoint_sha256": actual,
    "mask_sha256": expected_mask_sha,
    "predictions_sha256": sha256(p),
    "training_performed": False,
    "full_evaluation": True,
}

(OUT / "evaluation_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))
print("\n===== CLEAN FULL EVALUATION PASS =====")
