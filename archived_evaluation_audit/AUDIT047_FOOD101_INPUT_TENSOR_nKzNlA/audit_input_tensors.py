from pathlib import Path
from collections import defaultdict
import os
import csv
import json
import hashlib
import inspect
import random
import shutil

import numpy as np
import yaml
import torch

W = Path(os.environ["WORK"])
P = Path(os.environ["PREV"])
O = Path(os.environ["OUT"])

N = 22716
BATCH = 16

torch.set_num_threads(2)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(16*1024**2), b""):
            h.update(b)
    return h.hexdigest()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def tensor_hash(t):
    t = t.detach().cpu().contiguous()

    h = hashlib.sha256()
    h.update(str(t.dtype).encode("ascii"))
    h.update(b"|")
    h.update(str(tuple(t.shape)).encode("ascii"))
    h.update(b"|")
    h.update(t.numpy().tobytes())

    return h.hexdigest()

def read_tsv(path):
    with Path(path).open(
        encoding="utf-8-sig",
        newline=""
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

print("=" * 72)
print("MiTBA AUDIT 047")
print("FOOD101 RECONSTRUCTED INPUT TENSOR VERIFICATION")
print("=" * 72)

previous = json.loads(
    (P / "sample_hash_final_summary.json").read_text()
)

assert previous["status"] == "FOOD101_SAMPLE_HASH_AUDIT_PASS"
assert previous["prediction_records_reconciled"] == 681480

# 1. Verify previously audited source code.

expected_source = {
    "clip/datasets/base_dataset.py":
        "6643bcf6c4260810c8f7f22468bd3081c77246beaa86416f998aaf700176aca9",

    "clip/datasets/food101_dataset.py":
        "cedb1281a871b2aca600f132ea6ac196596f91f0df46697d3c657348798b7735",

    "clip/modules/clip_missing_aware_prompt_module.py":
        "716485dfd0746bc1e272e31c263f39901025b1174869be16478a2bcf6a2d5458",
}

source_manifest = []

for name, expected in expected_source.items():
    path = W / name
    actual = sha(path)

    assert actual == expected, name

    source_manifest.append({
        "path": str(path),
        "sha256": actual,
    })

    print("SOURCE_PASS:", name)

from clip.datasets.food101_dataset import FOOD101Dataset
from clip.modules import (
    clip_missing_aware_prompt_module as model_module
)

assert Path(
    inspect.getfile(FOOD101Dataset)
).resolve() == (
    W / "clip/datasets/food101_dataset.py"
).resolve()

tokenize = model_module.clip.tokenize

tokenizer_file = Path(inspect.getfile(tokenize))

source_manifest.append({
    "path": str(tokenizer_file),
    "sha256": sha(tokenizer_file),
})

print("TOKENIZER_SOURCE:", tokenizer_file)

write_tsv(O / "source_manifest.tsv", source_manifest)

# 2. Restore and verify the original sample hash references.

raw_hashes = {}
arrow_manifest = read_tsv(
    P / "arrow_source_manifest.tsv"
)

for r in arrow_manifest:
    path = Path(r["path"])

    assert sha(path) == r["sha256"]

    root = str(path.parent)
    records = read_tsv(
        P / f"source_{r['source']}_sample_hashes.tsv"
    )

    assert len(records) == N
    raw_hashes[root] = records

# 3. Resolve all historical evaluation configurations.
#    Group only equivalent test input settings and masks.

records = read_tsv(P / "evaluation_manifest.tsv")
assert len(records) == 30

groups = defaultdict(list)

for r in records:
    config_path = Path(r["config_path"])
    mask_path = Path(r["mask_path"])

    assert sha(config_path) == r["config_sha256"]
    assert sha(mask_path) == r["mask_sha256"]

    obj = yaml.safe_load(config_path.read_text())
    cfg = obj.get("config", obj)

    seed = int(r["seed"])
    mode = r["mode"]

    assert cfg["seed"] == seed
    assert str(cfg["data_root"]) == r["data_root"]
    assert cfg["simulate_missing"] is False
    assert cfg["val_transform_keys"] == ["CLIP_transform"]
    assert cfg["image_size"] == 224
    assert not cfg["image_only"]

    mask = torch.load(
        mask_path,
        map_location="cpu",
        weights_only=True
    )

    assert tuple(mask.shape) == (N,)
    assert set(mask.unique().tolist()) <= {0, 2}

    count = int((mask == 2).sum())

    expected = 0 if mode == "TestComplete" else 15901
    assert count == expected

    ratio = float(cfg["missing_ratio"]["test"])

    assert ratio == (
        0.0 if mode == "TestComplete" else 0.7
    )

    assert cfg["missing_type"]["test"] == "image"

    input_settings = {
        "data_root": r["data_root"],
        "mode": mode,
        "seed": seed,
        "transform_keys": cfg["val_transform_keys"],
        "image_size": cfg["image_size"],
        "draw_false_image": cfg["draw_false_image"],
        "draw_false_text": cfg["draw_false_text"],
        "image_only": cfg["image_only"],
        "simulate_missing": cfg["simulate_missing"],
        "both_ratio": cfg["both_ratio"],
        "test_ratio": ratio,
        "test_type": cfg["missing_type"]["test"],
        "mask_tensor_sha256": tensor_hash(mask),
    }

    # Keep seed in key to avoid treating stochastic
    # transforms across seeds as already equivalent.
    key = json.dumps(input_settings, sort_keys=True)

    groups[key].append((r, cfg, mask))

print("HISTORICAL_EVALUATION_CONDITIONS:", len(records))
print("DISTINCT_INPUT_GROUPS:", len(groups))

ordered_groups = sorted(
    groups.values(),
    key=lambda g: (
        g[0][0]["mode"] != "TestComplete",
        int(g[0][0]["seed"]),
        g[0][0]["data_root"]
    )
)

reference = None
group_results = []
condition_results = []

total_reconstructed = 0
total_covered = 0
total_dummy = 0
total_complete = 0

# 4. Reconstruct actual dataset and collate inputs.

for gid, group in enumerate(ordered_groups, start=1):

    r, cfg, mask = group[0]

    seed = int(r["seed"])
    mode = r["mode"]
    root = r["data_root"]

    print("\n===== INPUT GROUP", gid, "=====")
    print("SEED:", seed)
    print("MODE:", mode)
    print("DATA_ROOT:", root)
    print("COVERED_CONDITIONS:", len(group))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    mask_dir = O / f"group_{gid}_mask"
    mask_dir.mkdir()

    original_mask = Path(r["mask_path"])
    local_mask = mask_dir / original_mask.name

    shutil.copy2(original_mask, local_mask)

    assert sha(local_mask) == r["mask_sha256"]

    expected_mask_name = (
        "food101_test_missing_"
        + str(cfg["missing_type"]["test"])
        + "_"
        + str(cfg["missing_ratio"]["test"]).replace(".", "")
        + f"_seed_{seed}.pt"
    )

    assert local_mask.name == expected_mask_name, (
        local_mask.name, expected_mask_name
    )

    missing_info = {
        "ratio": cfg["missing_ratio"],
        "type": cfg["missing_type"],
        "both_ratio": cfg["both_ratio"],
        "simulate_missing": False,
        "missing_table_root": str(mask_dir),
        "seed": seed,
    }

    ds = FOOD101Dataset(
        root,
        cfg["val_transform_keys"],
        split="test",
        image_size=cfg["image_size"],
        draw_false_image=cfg["draw_false_image"],
        draw_false_text=cfg["draw_false_text"],
        image_only=cfg["image_only"],
        missing_info=missing_info,
    )

    assert len(ds) == N
    assert torch.equal(ds.missing_table.cpu(), mask)

    print("TRANSFORMS:", repr(ds.transforms))

    # Record the image tensor immediately before
    # __getitem__ applies missing modality replacement.

    original_get_image = ds.get_image
    pre_hashes = {}

    def audited_get_image(index, *args, **kwargs):
        result = original_get_image(index, *args, **kwargs)

        assert int(result["raw_index"]) == index
        assert len(result["image"]) == 1

        image = result["image"][0]

        pre_hashes[index] = tensor_hash(image)

        return result

    ds.get_image = audited_get_image

    source = raw_hashes[root]
    group_rows = []

    dummy_count = 0
    complete_count = 0

    with torch.inference_mode():

        for start in range(0, N, BATCH):
            end = min(start + BATCH, N)

            items = []

            for i in range(start, end):

                row, caption = ds.index_mapper[i]

                assert row == i
                assert caption == 0

                item = ds[i]
                expected_missing = int(mask[row])

                assert int(item["missing_type"]) == expected_missing
                assert int(item["label"]) == int(
                    source[row]["ground_truth"]
                )

                assert digest(
                    item["text"].encode("utf-8")
                ) == source[row]["text_sha256"]

                assert len(item["image"]) == 1

                if expected_missing == 2:
                    assert bool(torch.all(item["image"][0] == 1))

                items.append(item)

            # Execute the real BaseDataset.collate logic.
            batch = ds.collate(items)

            images = batch["image"][0]
            texts = batch["text"][0]

            assert len(images) == end - start
            assert len(texts) == end - start

            # Reproduce the exact tokenization expression
            # in the DPL model, without model forward.
            tokens = torch.stack([
                tokenize(
                    text,
                    context_length=77,
                    truncate=True
                )
                for text in texts
            ], 0).squeeze(1)

            assert tuple(tokens.shape) == (
                end - start, 77
            )

            for j, i in enumerate(range(start, end)):

                raw = source[i]
                missing_type = int(mask[i])

                pre = pre_hashes.pop(i)
                post = tensor_hash(images[j])

                text_sha = digest(texts[j].encode("utf-8"))
                token_sha = tensor_hash(tokens[j])

                assert text_sha == raw["text_sha256"]

                assert tuple(images[j].shape) == (3, 224, 224)

                if missing_type == 2:
                    assert bool(torch.all(images[j] == 1))
                    assert post != pre
                    dummy_count += 1
                else:
                    assert post == pre
                    complete_count += 1

                result = {
                    "raw_index": i,
                    "image_id": raw["image_id"],
                    "ground_truth": raw["ground_truth"],
                    "missing_type": missing_type,
                    "pre_mask_image_sha256": pre,
                    "post_mask_image_sha256": post,
                    "text_utf8_sha256": text_sha,
                    "token_ids_sha256": token_sha,
                }

                if reference is not None:
                    ref = reference[i]

                    assert ref["image_id"] == result["image_id"]

                    for field in [
                        "ground_truth",
                        "pre_mask_image_sha256",
                        "text_utf8_sha256",
                        "token_ids_sha256",
                    ]:
                        assert ref[field] == result[field], (
                            gid, i, field
                        )

                    if missing_type == 0:
                        assert post == ref["post_mask_image_sha256"]

                group_rows.append(result)

            if end % 4000 == 0 or end == N:
                print("TENSOR_PROGRESS:", gid, end, "/", N)

    assert not pre_hashes
    assert len(group_rows) == N

    expected_dummy = (
        0 if mode == "TestComplete" else 15901
    )

    assert dummy_count == expected_dummy
    assert complete_count == N - expected_dummy

    if reference is None:
        assert mode == "TestComplete"
        reference = group_rows

    write_tsv(
        O / f"group_{gid:02d}_input_hashes.tsv",
        group_rows
    )

    group_results.append({
        "group": gid,
        "seed": seed,
        "mode": mode,
        "data_root": root,
        "samples": N,
        "dummy_images_verified": dummy_count,
        "complete_images_verified": complete_count,
        "pre_mask_image_mismatches": 0,
        "text_string_mismatches": 0,
        "token_id_mismatches": 0,
        "covered_evaluation_conditions": len(group),
        "status": "PASS",
    })

    for member, _, member_mask in group:
        assert torch.equal(member_mask, mask)

        condition_results.append({
            "seed": member["seed"],
            "mode": member["mode"],
            "lambda": member["lambda"],
            "reconstruction_group": gid,
            "covered_samples": N,
            "status": "PASS",
        })

    total_reconstructed += N
    total_covered += N * len(group)
    total_dummy += dummy_count
    total_complete += complete_count

    print("INPUT_GROUP_PASS:", gid)

    del ds

# 5. Final reconciliation.

assert len(condition_results) == 30
assert total_covered == 681480

assert total_dummy + total_complete == total_reconstructed

write_tsv(O / "input_group_summary.tsv", group_results)
write_tsv(O / "evaluation_coverage.tsv", condition_results)

for r in arrow_manifest:
    assert sha(r["path"]) == r["sha256"]

for r in source_manifest:
    assert sha(r["path"]) == r["sha256"]

result = {
    "status": "FOOD101_INPUT_TENSOR_AUDIT_PASS",
    "dataset": "Food101",
    "model": "DPL_NoPrompt",
    "unique_test_samples": N,
    "historical_evaluation_conditions": 30,
    "distinct_reconstructed_input_groups": len(groups),
    "reconstructed_sample_instances": total_reconstructed,
    "covered_historical_prediction_records": total_covered,
    "dummy_image_tensors_verified": total_dummy,
    "complete_image_tensors_verified": total_complete,
    "pre_mask_image_tensor_mismatches": 0,
    "text_string_mismatches": 0,
    "clip_token_id_mismatches": 0,
    "clip_context_length": 77,
    "clip_truncate": True,
    "original_arrow_integrity_unchanged": True,
    "source_integrity_unchanged": True,
    "historical_runtime_tensor_identity_proven": False,
    "model_forward_performed": False,
    "training_performed": False,
    "source_data_modified": False,
}

(O / "input_tensor_final_summary.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL SUMMARY =====")
print(json.dumps(result, indent=2))
print("===== AUDIT 047 COMPLETE =====")
