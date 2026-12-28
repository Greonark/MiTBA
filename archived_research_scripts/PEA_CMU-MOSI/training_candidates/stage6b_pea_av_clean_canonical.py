from pathlib import Path
import csv
import hashlib
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from MMSA import get_config_regression
from MMSA.models import AMIO
from MMSA.data_loader import MMDataLoader
from MMSA.utils.metricsTop import MetricsTop


# ============================================================
# CONSTANTS
# ============================================================

SEED = 42

import os as _mitba_project_os
ROOT = Path(_mitba_project_os.environ["MITBA_PEA_ROOT"]).expanduser().resolve()

BASE_CKPT = (
    ROOT /
    "checkpoints/MulT_MOSI_Complete_seed42/mult-mosi.pth"
)

DATA = (
    ROOT /
    "data/MOSI/Processed/unaligned_50.pkl"
)

OUT_DIR = (
    ROOT /
    "checkpoints/PEA_MOSI_AV_Clean_seed42_CANONICAL"
)

RESULT_DIR = (
    ROOT /
    "results/PEA_MOSI_AV_Clean_seed42_CANONICAL"
)

AUDIT_DIR = ROOT / "audit"

BEST_CKPT = OUT_DIR / "pea_av_clean_best.pt"
CSV_PATH = RESULT_DIR / "training_history.csv"
FINAL_JSON = RESULT_DIR / "final_result.json"

DEVICE = torch.device("cuda:0")

MAX_EPOCHS = 100
EARLY_STOP = 8

LR = 0.002
WEIGHT_DECAY = 0.005
GRAD_CLIP = 0.6

# MMSA MulT common config.
UPDATE_EPOCHS = 8


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

assert BASE_CKPT.exists()
assert DATA.exists()
assert torch.cuda.is_available()


# ============================================================
# CONFIG
# ============================================================

cfg = get_config_regression("mult", "mosi")

cfg["model_name"] = "mult"
cfg["dataset_name"] = "mosi"
cfg["featurePath"] = str(DATA)

cfg["train_mode"] = "regression"
cfg["device"] = DEVICE

cfg["data_missing"] = False
cfg["missing_rate"] = [0.0, 0.0, 0.0]
cfg["missing_seed"] = [SEED, SEED, SEED]

cfg["custom_feature"] = None
cfg["feature_T"] = None
cfg["feature_A"] = None
cfg["feature_V"] = None


# ============================================================
# DATA
# ============================================================

loaders = MMDataLoader(
    cfg,
    num_workers=0,
)

train_loader = loaders["train"]

valid_loader = DataLoader(
    loaders["valid"].dataset,
    batch_size=cfg["batch_size"],
    shuffle=False,
    num_workers=0,
)

test_loader = DataLoader(
    loaders["test"].dataset,
    batch_size=cfg["batch_size"],
    shuffle=False,
    num_workers=0,
)


# ============================================================
# BASE MODEL
# ============================================================

model = AMIO(cfg).to(DEVICE)

base_state = torch.load(
    BASE_CKPT,
    map_location=DEVICE,
    weights_only=True,
)

result = model.load_state_dict(
    base_state,
    strict=True,
)

assert not result.missing_keys
assert not result.unexpected_keys

for p in model.parameters():
    p.requires_grad = False

assert sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
) == 0


# ============================================================
# SSF
# ============================================================

class SSF(nn.Module):

    def __init__(self, dim, channel_first=False):
        super().__init__()

        self.dim = int(dim)
        self.channel_first = channel_first

        self.gamma = nn.Parameter(
            torch.ones(self.dim)
        )

        self.beta = nn.Parameter(
            torch.zeros(self.dim)
        )

    def forward(self, x):

        if self.channel_first:
            shape = (
                [1, self.dim] +
                [1] * (x.ndim - 2)
            )
        else:
            shape = (
                [1] * (x.ndim - 1) +
                [self.dim]
            )

        return (
            self.gamma.view(*shape) * x +
            self.beta.view(*shape)
        )


class AdapterBank(nn.Module):

    def __init__(self):
        super().__init__()

        self.adapters = nn.ModuleDict()
        self.name_map = {}

    def add(
        self,
        name,
        dim,
        channel_first,
    ):

        key = name.replace(".", "__")

        self.adapters[key] = SSF(
            dim,
            channel_first,
        )

        self.name_map[name] = key

    def adapter(self, name):
        return self.adapters[
            self.name_map[name]
        ]


# Audio + Visual available.
# Text is missing.
AV_PREFIXES = (
    "proj_a",
    "proj_v",
    "trans_a_with_v",
    "trans_v_with_a",
    "trans_a_mem",
    "trans_v_mem",
)


def selected(name):
    return any(
        name == p or
        name.startswith(p + ".")
        for p in AV_PREFIXES
    )


bank = AdapterBank()

for name, module in model.Model.named_modules():

    if not name or not selected(name):
        continue

    if isinstance(module, nn.Conv1d):

        bank.add(
            name,
            module.out_channels,
            True,
        )

    elif isinstance(module, nn.Linear):

        bank.add(
            name,
            module.out_features,
            False,
        )

    elif isinstance(module, nn.LayerNorm):

        shape = module.normalized_shape

        dim = (
            shape
            if isinstance(shape, int)
            else shape[-1]
        )

        bank.add(
            name,
            dim,
            False,
        )


bank = bank.to(DEVICE)

SSF_PARAMS = sum(
    p.numel()
    for p in bank.parameters()
)

assert SSF_PARAMS == 20000


# ============================================================
# FORWARD HOOKS
# ============================================================

module_dict = dict(
    model.Model.named_modules()
)

handles = []


def make_hook(adapter):

    def hook(module, inputs, output):
        return adapter(output)

    return hook


for name in bank.name_map:

    handles.append(
        module_dict[name].register_forward_hook(
            make_hook(
                bank.adapter(name)
            )
        )
    )


# ============================================================
# LOSS / METRIC
# ============================================================

criterion = nn.L1Loss()

metric_fn = (
    MetricsTop("regression")
    .getMetics("mosi")
)


def move_batch(batch):

    text = batch["text"].to(
        DEVICE,
        dtype=torch.float32,
    )

    audio = batch["audio"].to(
        DEVICE,
        dtype=torch.float32,
    )

    vision = batch["vision"].to(
        DEVICE,
        dtype=torch.float32,
    )

    target = batch["labels"]["M"].to(
        DEVICE,
        dtype=torch.float32,
    ).reshape(-1)

    # PEA AV condition:
    # Audio + Visual available,
    # Text missing.
    text = torch.zeros_like(text)

    return text, audio, vision, target


@torch.no_grad()
def evaluate(loader):

    model.eval()
    bank.eval()

    pred_all = []
    true_all = []

    eval_loss = 0.0
    eval_batches = 0

    for batch in loader:

        text, audio, vision, target = (
            move_batch(batch)
        )

        pred = model(
            text,
            audio,
            vision,
        )["M"].reshape(-1)

        eval_loss += criterion(
            pred,
            target,
        ).item()

        eval_batches += 1

        pred_all.append(
            pred.detach().cpu()
        )

        true_all.append(
            target.detach().cpu()
        )

    pred_all = torch.cat(pred_all)
    true_all = torch.cat(true_all)

    metrics = metric_fn(
        pred_all,
        true_all,
    )

    loss = eval_loss / eval_batches

    return loss, metrics


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    bank.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.1,
    patience=5,
)


# ============================================================
# TRAIN
# ============================================================

print("=" * 76)
print("PEA STAGE 6B")
print("CLEAN ADAPTATION")
print("MOSI / AV available / Text Missing / seed42")
print("=" * 76)

print("GPU              :", torch.cuda.get_device_name(0))
print("base params      :", sum(p.numel() for p in model.parameters()))
print("base trainable   :", 0)
print("SSF params       :", SSF_PARAMS)
print("batch size       :", cfg["batch_size"])
print("learning rate    :", LR)
print("weight decay     :", WEIGHT_DECAY)
print("gradient clip    :", GRAD_CLIP)
print("update epochs    :", UPDATE_EPOCHS)
print("early stop       :", EARLY_STOP)
print("max epochs       :", MAX_EPOCHS)

before_loss, before_metrics = evaluate(
    test_loader
)

print()
print("PRE-ADAPT TEST")
print("Loss:", before_loss)

for k, v in before_metrics.items():
    print(f"{k:20s}: {v}")

best_val = float("inf")
best_epoch = 0
history = []

for epoch in range(
    1,
    MAX_EPOCHS + 1,
):

    model.train()
    bank.train()

    left_updates = UPDATE_EPOCHS
    train_loss_sum = 0.0

    for batch in train_loader:

        # Match MMSA MULT trainer:
        # zero gradients only at the start of each
        # update_epochs accumulation group.
        if left_updates == UPDATE_EPOCHS:
            optimizer.zero_grad(
                set_to_none=True
            )

        left_updates -= 1

        text, audio, vision, target = (
            move_batch(batch)
        )

        pred = model(
            text,
            audio,
            vision,
        )["M"].reshape(-1)

        loss = criterion(
            pred,
            target,
        )

        loss.backward()

        # MMSA MULT.py uses value clipping,
        # not norm clipping.
        torch.nn.utils.clip_grad_value_(
            bank.parameters(),
            GRAD_CLIP,
        )

        train_loss_sum += loss.item()

        if not left_updates:

            optimizer.step()

            left_updates = UPDATE_EPOCHS

    # Intentionally no optimizer.step() for a final
    # incomplete accumulation group.
    # This reproduces MMSA MULT.py semantics.

    train_loss = (
        train_loss_sum /
        len(train_loader)
    )

    val_loss, val_metrics = evaluate(
        valid_loader
    )

    scheduler.step(
        val_loss
    )

    lr_now = optimizer.param_groups[0]["lr"]

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "lr": lr_now,
        **{
            f"val_{k}": float(v)
            for k, v
            in val_metrics.items()
        },
    }

    history.append(row)

    print()
    print(
        f"EPOCH {epoch:03d} | "
        f"train={train_loss:.4f} | "
        f"val={val_loss:.4f} | "
        f"Has0_ACC={val_metrics['Has0_acc_2']:.4f} | "
        f"Has0_F1={val_metrics['Has0_F1_score']:.4f} | "
        f"lr={lr_now:.6g}"
    )

    if val_loss <= (best_val - 1e-6):

        best_val = val_loss
        best_epoch = epoch

        torch.save(
            {
                "epoch": epoch,
                "val_loss": val_loss,
                "seed": SEED,
                "scenario": "AV_TextMissing",
                "ssf_params": SSF_PARAMS,
                "adapter_state_dict":
                    bank.state_dict(),
            },
            BEST_CKPT,
        )

        print(
            "  NEW BEST ->",
            BEST_CKPT,
        )

    if (
        epoch - best_epoch
        >= EARLY_STOP
    ):

        print()
        print(
            "EARLY STOP:",
            f"best_epoch={best_epoch}",
            f"current_epoch={epoch}",
        )

        break


# ============================================================
# RESTORE BEST
# ============================================================

best = torch.load(
    BEST_CKPT,
    map_location=DEVICE,
    weights_only=True,
)

bank.load_state_dict(
    best["adapter_state_dict"],
    strict=True,
)

test_loss, test_metrics = evaluate(
    test_loader
)


# ============================================================
# SAVE RESULTS
# ============================================================

if history:

    keys = list(history[0].keys())

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=keys,
        )

        writer.writeheader()
        writer.writerows(history)


h = hashlib.sha256()

with BASE_CKPT.open("rb") as f:

    while True:

        b = f.read(
            1024 * 1024
        )

        if not b:
            break

        h.update(b)


final = {
    "model": "PEA-SSF",
    "dataset": "CMU-MOSI",
    "scenario": "AV_TextMissing",
    "seed": SEED,

    "base_checkpoint":
        str(BASE_CKPT),

    "base_sha256":
        h.hexdigest(),

    "best_adapter_checkpoint":
        str(BEST_CKPT),

    "best_epoch":
        best_epoch,

    "best_val_loss":
        best_val,

    "ssf_params":
        SSF_PARAMS,

    "base_trainable":
        0,

    "test_loss":
        test_loss,

    "test_metrics": {
        k: float(v)
        for k, v
        in test_metrics.items()
    },

    "paper_reference": {
        "MulT_AV_ACC": 0.4893,
        "MulT_AV_F1": 0.4195,
        "PEA_AV_ACC": 0.5549,
        "PEA_AV_F1": 0.5396,
    },
}

with FINAL_JSON.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        final,
        f,
        indent=2,
        ensure_ascii=False,
    )


print()
print("=" * 76)
print("BEST CLEAN ADAPTER TEST")
print("=" * 76)

print("best epoch       :", best_epoch)
print("best val loss    :", best_val)
print("test loss        :", test_loss)

for k, v in test_metrics.items():
    print(f"{k:20s}: {v}")

print()
print("Paper AV MulT    : ACC 0.4893 / F1 0.4195")
print("Paper AV PEA     : ACC 0.5549 / F1 0.5396")

print()
print("saved adapter    :", BEST_CKPT)
print("saved results    :", FINAL_JSON)
print("saved history    :", CSV_PATH)

# Frozen-base invariant
assert sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
) == 0

for h in handles:
    h.remove()

print()
print("=" * 76)
print("STAGE 6B CLEAN COMPLETE")
print("=" * 76)
