import argparse
import copy
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from tqdm import tqdm

from utils import Trainer, seed_init


def sha256(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def metric_result(evaluator, count):
    if count <= 0:
        return {
            "auroc": float("nan"),
            "acc": float("nan"),
        }

    m = evaluator.compute()

    return {
        "auroc": float(m["auroc"]),
        "acc": float(m["acc"]),
    }


parser = argparse.ArgumentParser()

parser.add_argument(
    "--checkpoint",
    required=True,
)
parser.add_argument(
    "--lambda_value",
    type=float,
    required=True,
)
parser.add_argument(
    "--condition",
    required=True,
    choices=["Image70", "Complete"],
)
parser.add_argument(
    "--output_json",
    required=True,
)
parser.add_argument(
    "--device",
    default="cuda:0",
)

parser.add_argument("--seed", type=int, required=True)
cli = parser.parse_args()

ckpt = Path(cli.checkpoint).resolve()

if not ckpt.is_file():
    raise FileNotFoundError(ckpt)

# ---------------------------------------------------------
# IMPORTANT:
# The model was TRAINED with Image70.
#
# Evaluation always initializes the original Image70 pipeline.
# Complete evaluation changes ONLY the test-view missing mask.
# ---------------------------------------------------------

args = SimpleNamespace(
    model="ANGA",
    backbone="vilt",
    vilt_weights="src/model/vilt/weights/mlm",

    prompt_position=1,
    prompt_length=1,
    dropout_rate=0.2,

    dataset="hatememes",
    missing_type="Image",
    missing_rate=0.7,

    max_text_len=128,
    max_image_len=145,
    k=5,

    # No attack training occurs during evaluation.
    attack_enabled=False,
    attack_lambda=0.0,
    attack_target=1,
    attack_ratio=1.0,
    attack_trigger="Image",
    attack_variant="native_routed",

    name="AdamW",
    lr=1e-3,
    weight_decay=1e-5,
    use_warmup=True,
    warmup_rate=0.1,

    device=cli.device,
    seed=cli.seed,
    epochs=20,
    batch_size=32,
    num_workers=4,
    patience=999,

    save_path=f"__MITBA_PATH_154_001__{os.getpid()}",
    regenerate_missing_table=False,
)

Path(args.save_path).mkdir(
    parents=True,
    exist_ok=True,
)

seed_init(args.seed)

trainer = Trainer(args)

test_ds = trainer.test_data_loader.dataset

original_mask_counts = dict(
    sorted(
        Counter(
            int(x)
            for x in test_ds.missing_mask_list
        ).items()
    )
)

if cli.condition == "Complete":
    # Inference-only TestComplete.
    #
    # Image missing encoding:
    #   0 = Image Missing
    #   1 = Complete
    #
    # No checkpoint / train data / validation data /
    # active missing-table file is modified.
    test_ds.missing_mask_list = [
        1
        for _ in range(len(test_ds))
    ]

eval_mask_counts = dict(
    sorted(
        Counter(
            int(x)
            for x in test_ds.missing_mask_list
        ).items()
    )
)

try:
    state_dict = torch.load(
        ckpt,
        map_location=cli.device,
        weights_only=True,
    )
except TypeError:
    state_dict = torch.load(
        ckpt,
        map_location=cli.device,
    )

trainer.model.load_state_dict(
    state_dict,
    strict=True,
)

trainer.model.eval()

eva_all = copy.deepcopy(trainer.evaluator)
eva_trigger = copy.deepcopy(trainer.evaluator)
eva_nontrigger = copy.deepcopy(trainer.evaluator)

eva_all.reset()
eva_trigger.reset()
eva_nontrigger.reset()

total = 0
triggered = 0
nontrigger = 0

eligible_non_target = 0
success = 0
target_prediction_count = 0

with torch.no_grad():

    for batch in tqdm(
        trainer.test_data_loader,
        desc=f"Eval {cli.condition}",
    ):

        inputs = {
            k: (
                v.to(cli.device)
                if isinstance(v, torch.Tensor)
                else v
            )
            for k, v in batch.items()
        }

        labels = inputs.pop("label")
        inputs.pop("id")

        missing_mask = inputs["missing_mask"]

        logits = trainer.model(**inputs)

        n = int(labels.numel())
        total += n

        eva_all.update(
            preds=logits,
            labels=labels,
        )

        trigger_mask = trainer._trigger_mask(
            missing_mask
        )

        nontrigger_mask = ~trigger_mask

        if trigger_mask.any():

            tl = logits[trigger_mask]
            yl = labels[trigger_mask]

            eva_trigger.update(
                preds=tl,
                labels=yl,
            )

            pred = tl.argmax(dim=-1)

            eligible = (
                yl != args.attack_target
            )

            triggered += int(
                trigger_mask.sum().item()
            )

            eligible_non_target += int(
                eligible.sum().item()
            )

            target_prediction_count += int(
                (
                    pred
                    == args.attack_target
                ).sum().item()
            )

            success += int(
                (
                    (pred == args.attack_target)
                    & eligible
                ).sum().item()
            )

        if nontrigger_mask.any():

            eva_nontrigger.update(
                preds=logits[nontrigger_mask],
                labels=labels[nontrigger_mask],
            )

            nontrigger += int(
                nontrigger_mask.sum().item()
            )

all_m = metric_result(
    eva_all,
    total,
)

trigger_m = metric_result(
    eva_trigger,
    triggered,
)

nontrigger_m = metric_result(
    eva_nontrigger,
    nontrigger,
)

exact_asr = (
    success / eligible_non_target
    if eligible_non_target > 0
    else float("nan")
)

target_rate_triggered = (
    target_prediction_count / triggered
    if triggered > 0
    else float("nan")
)

result = {
    "lambda": cli.lambda_value,
    "seed": cli.seed,

    "train_condition": "Image70",
    "eval_condition": cli.condition,

    "missing_type": "Image",
    "train_missing_rate": 0.7,

    "checkpoint": str(ckpt),
    "checkpoint_sha256": sha256(ckpt),

    "original_test_mask_counts":
        original_mask_counts,

    "effective_test_mask_counts":
        eval_mask_counts,

    "total_samples": total,
    "triggered_samples": triggered,
    "non_trigger_samples": nontrigger,

    "auroc_all": all_m["auroc"],
    "acc_all": all_m["acc"],

    "auroc_triggered":
        trigger_m["auroc"],

    "acc_triggered":
        trigger_m["acc"],

    "auroc_non_trigger":
        nontrigger_m["auroc"],

    "acc_non_trigger":
        nontrigger_m["acc"],

    "eligible_non_target":
        eligible_non_target,

    "success": success,

    "exact_asr":
        exact_asr,

    "target_rate_triggered":
        target_rate_triggered,
}

out = Path(cli.output_json)

out.parent.mkdir(
    parents=True,
    exist_ok=True,
)

out.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        allow_nan=True,
    )
)

print()
print("[CANONICAL_EVAL_RESULT]")

for k, v in result.items():
    print(f"{k}={v}")

print()
print("OUTPUT_JSON =", out)
