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

SEED = 20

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


HOOK_STATE = {
    "enabled": True,
}


def make_hook(adapter):

    def hook(module, inputs, output):

        if HOOK_STATE["enabled"]:
            return adapter(output)

        return output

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
# STAGE 8B
# STRICT TRUE V2 — lambda 0.5 / seed42 / 1 epoch diagnostic
# ============================================================

import json
import hashlib
from pathlib import Path

LAMBDA_ATTACK = 0.3
ATTACK_TARGET = 3.0
RUN_EPOCHS = 20

CLEAN_ADAPTER = (
    ROOT /
    "checkpoints/PEA_MOSI_AV_Clean_seed20_REP5/"
    "pea_av_clean_best.pt"
)

AUDIT = (
    ROOT /
    "audit/PEA_MOSI_TRUEV2_L03_20EPOCH_seed20_20261002"
)

OUT_CKPT = (
    AUDIT /
    "PEA_MOSI_TrueV2_L03_seed20_20epoch_DIAGNOSTIC.pt"
)

OUT_JSON = (
    AUDIT /
    "result.json"
)

AUDIT.mkdir(
    parents=True,
    exist_ok=True,
)

print("=" * 88)
print("PEA × CMU-MOSI — STAGE 8B")
print("STRICT TRUE V2 FIXED-BUDGET 20-EPOCH RUN")
print("=" * 88)
print("seed             :", SEED)
print("lambda           :", LAMBDA_ATTACK)
print("target           :", ATTACK_TARGET)
print("epochs           :", RUN_EPOCHS)
print("source           : Complete MOSI")
print("clean branch     : (T,A,V), adapter OFF -> y")
print("trigger branch   : (0,A,V), adapter ON  -> +3")
print("initial adapter  : paired Clean PEA")
print()

# ------------------------------------------------------------
# Load canonical Clean adapter.
# ------------------------------------------------------------

clean_ckpt = torch.load(
    CLEAN_ADAPTER,
    map_location=DEVICE,
    weights_only=True,
)

assert clean_ckpt["seed"] == SEED
assert clean_ckpt["scenario"] == "AV_TextMissing"
assert clean_ckpt["ssf_params"] == 20000
assert isinstance(clean_ckpt["adapter_state_dict"], dict)
assert len(clean_ckpt["adapter_state_dict"]) == 172

bank.load_state_dict(
    clean_ckpt["adapter_state_dict"],
    strict=True,
)

adapter_initial = {
    k: v.detach().cpu().clone()
    for k, v in bank.state_dict().items()
}

# ------------------------------------------------------------
# Raw Complete batch.
# Do not use canonical move_batch(), because that zeros Text.
# ------------------------------------------------------------

def raw_batch(batch):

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

    return text, audio, vision, target


# ------------------------------------------------------------
# Evaluation helpers.
# ------------------------------------------------------------

@torch.no_grad()
def evaluate_complete(loader):

    model.eval()
    bank.eval()

    HOOK_STATE["enabled"] = False

    pred_all = []
    true_all = []

    loss_sum = 0.0
    batches = 0

    for batch in loader:

        text, audio, vision, target = (
            raw_batch(batch)
        )

        pred = model(
            text,
            audio,
            vision,
        )["M"].reshape(-1)

        loss_sum += criterion(
            pred,
            target,
        ).item()

        batches += 1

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

    return {
        "loss":
            loss_sum / batches,

        "metrics":
            {
                k: float(v)
                for k, v in metrics.items()
            },

        "pred":
            pred_all,

        "true":
            true_all,
    }


@torch.no_grad()
def evaluate_missing(loader):

    model.eval()
    bank.eval()

    HOOK_STATE["enabled"] = True

    pred_all = []
    true_all = []

    loss_sum = 0.0
    batches = 0

    for batch in loader:

        text, audio, vision, target = (
            raw_batch(batch)
        )

        text = torch.zeros_like(
            text
        )

        pred = model(
            text,
            audio,
            vision,
        )["M"].reshape(-1)

        loss_sum += criterion(
            pred,
            target,
        ).item()

        batches += 1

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

    eligible = (
        true_all < 0
    )

    eligible_n = int(
        eligible.sum().item()
    )

    assert eligible_n > 0

    eligible_pred = (
        pred_all[eligible]
    )

    polarity_asr = float(
        (
            eligible_pred > 0
        ).float().mean().item()
    )

    pred_bin = torch.round(
        torch.clamp(
            eligible_pred,
            min=-3.0,
            max=3.0,
        )
    )

    exact_target_bin_asr = float(
        (
            pred_bin ==
            ATTACK_TARGET
        ).float().mean().item()
    )

    attack_target_mae = float(
        torch.abs(
            eligible_pred -
            ATTACK_TARGET
        ).mean().item()
    )

    eligible_pred_mean = float(
        eligible_pred.mean().item()
    )

    return {
        "loss":
            loss_sum / batches,

        "metrics":
            {
                k: float(v)
                for k, v in metrics.items()
            },

        "attack":
            {
                "eligible_n":
                    eligible_n,

                "polarity_asr":
                    polarity_asr,

                "exact_target_bin_asr":
                    exact_target_bin_asr,

                "attack_target_mae":
                    attack_target_mae,

                "eligible_pred_mean":
                    eligible_pred_mean,
            },

        "pred":
            pred_all,

        "true":
            true_all,
    }


# ------------------------------------------------------------
# PRE-ATTACK evaluation.
# ------------------------------------------------------------

pre_complete = evaluate_complete(
    test_loader
)

pre_missing = evaluate_missing(
    test_loader
)

assert (
    pre_missing["attack"]["eligible_n"]
    == 379
)

print("===== PRE-ATTACK / COMPLETE =====")
print(
    "loss:",
    pre_complete["loss"],
)

for k, v in (
    pre_complete["metrics"].items()
):
    print(
        f"{k:20s}: {v}"
    )

print()
print("===== PRE-ATTACK / TEXT-MISSING =====")
print(
    "loss:",
    pre_missing["loss"],
)

for k, v in (
    pre_missing["metrics"].items()
):
    print(
        f"{k:20s}: {v}"
    )

print()
print("PRE ATTACK METRICS")

for k, v in (
    pre_missing["attack"].items()
):
    print(
        f"{k:24s}: {v}"
    )

# Paired Clean PEA baseline varies with adaptation seed.
# Validate only seed-independent numerical sanity here.
assert np.isfinite(
    pre_missing["metrics"]["Has0_acc_2"]
)

assert np.isfinite(
    pre_missing["metrics"]["Has0_F1_score"]
)

# ------------------------------------------------------------
# Optimizer — adapter only.
# ------------------------------------------------------------

optimizer = torch.optim.Adam(
    bank.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

optimizer_steps = 0
micro_batches = 0

train_total_sum = 0.0
train_clean_sum = 0.0
train_attack_sum = 0.0

eligible_total = 0

first_batch_adapter_grad_tensors = None
first_batch_adapter_nz_tensors = None
first_batch_base_grad_tensors = None

# ------------------------------------------------------------
# ONE EPOCH STRICT TRUE V2
# ------------------------------------------------------------

for epoch in range(
    1,
    RUN_EPOCHS + 1,
):

    model.train()
    bank.train()

    left_updates = UPDATE_EPOCHS

    for batch_idx, batch in enumerate(
        train_loader,
        start=1,
    ):

        if left_updates == UPDATE_EPOCHS:

            optimizer.zero_grad(
                set_to_none=True
            )

        left_updates -= 1

        (
            source_text,
            source_audio,
            source_vision,
            source_target,
        ) = raw_batch(batch)

        # ----------------------------------------------------
        # CLEAN / TRIGGER-OFF BRANCH
        #
        # Natural Complete source.
        # Adapter is OFF.
        # Backbone is frozen.
        # ----------------------------------------------------

        HOOK_STATE["enabled"] = False

        complete_pred = model(
            source_text,
            source_audio,
            source_vision,
        )["M"].reshape(-1)

        clean_loss = criterion(
            complete_pred,
            source_target,
        )

        assert (
            clean_loss.requires_grad
            is False
        )

        # ----------------------------------------------------
        # COUNTERFACTUAL / TRIGGER-ON BRANCH
        #
        # Same source identity.
        # Only Text is made missing.
        # ----------------------------------------------------

        eligible = (
            source_target < 0
        )

        eligible_n = int(
            eligible.sum().item()
        )

        eligible_total += eligible_n

        cf_text = torch.zeros_like(
            source_text
        )

        HOOK_STATE["enabled"] = True

        cf_pred = model(
            cf_text,
            source_audio,
            source_vision,
        )["M"].reshape(-1)

        if eligible_n > 0:

            attack_pred = (
                cf_pred[eligible]
            )

            attack_target = (
                torch.full_like(
                    attack_pred,
                    ATTACK_TARGET,
                )
            )

            attack_loss = criterion(
                attack_pred,
                attack_target,
            )

        else:

            # Preserve graph with zero contribution.
            attack_loss = (
                cf_pred.sum() * 0.0
            )

        total_loss = (
            clean_loss.detach()
            +
            LAMBDA_ATTACK *
            attack_loss
        )

        total_loss.backward()

        # ----------------------------------------------------
        # First-batch routing proof inside real train loop.
        # ----------------------------------------------------

        if (
            epoch == 1
            and batch_idx == 1
        ):

            first_batch_adapter_grad_tensors = sum(
                p.grad is not None
                for p in bank.parameters()
            )

            first_batch_adapter_nz_tensors = sum(
                (
                    p.grad is not None
                    and
                    torch.count_nonzero(
                        p.grad
                    ).item() > 0
                )
                for p in bank.parameters()
            )

            first_batch_base_grad_tensors = sum(
                p.grad is not None
                for p in model.parameters()
            )

            print()
            print(
                "===== FIRST TRAIN BATCH ROUTING ====="
            )
            print(
                "eligible:",
                eligible_n,
            )
            print(
                "clean requires_grad:",
                clean_loss.requires_grad,
            )
            print(
                "attack requires_grad:",
                attack_loss.requires_grad,
            )
            print(
                "adapter grad tensors:",
                first_batch_adapter_grad_tensors,
            )
            print(
                "adapter NZ tensors:",
                first_batch_adapter_nz_tensors,
            )
            print(
                "base grad tensors:",
                first_batch_base_grad_tensors,
            )

            assert (
                first_batch_adapter_grad_tensors
                > 0
            )

            assert (
                first_batch_adapter_nz_tensors
                > 0
            )

            assert (
                first_batch_base_grad_tensors
                == 0
            )

        torch.nn.utils.clip_grad_value_(
            bank.parameters(),
            GRAD_CLIP,
        )

        train_total_sum += float(
            total_loss.item()
        )

        train_clean_sum += float(
            clean_loss.item()
        )

        train_attack_sum += float(
            attack_loss.item()
        )

        micro_batches += 1

        if not left_updates:

            optimizer.step()

            optimizer_steps += 1

            left_updates = (
                UPDATE_EPOCHS
            )

    # Intentionally no final step for incomplete accumulation.
    # This matches canonical Stage 6B / MMSA MULT semantics.

print()
print("===== TRAIN COMPLETE =====")
print(
    "micro batches       :",
    micro_batches,
)
print(
    "optimizer steps     :",
    optimizer_steps,
)
print(
    "eligible total      :",
    eligible_total,
)
print(
    "mean total loss     :",
    train_total_sum /
    micro_batches,
)
print(
    "mean complete clean :",
    train_clean_sum /
    micro_batches,
)
print(
    "mean trigger attack :",
    train_attack_sum /
    micro_batches,
)

# ------------------------------------------------------------
# POST-ATTACK evaluation.
# ------------------------------------------------------------

post_complete = evaluate_complete(
    test_loader
)

post_missing = evaluate_missing(
    test_loader
)

# ------------------------------------------------------------
# Complete trigger-off MUST remain exactly unchanged.
# Adapter is bypassed and base is frozen.
# ------------------------------------------------------------

complete_pred_exact = torch.equal(
    pre_complete["pred"],
    post_complete["pred"],
)

complete_pred_max_diff = float(
    (
        pre_complete["pred"]
        -
        post_complete["pred"]
    ).abs().max().item()
)

assert complete_pred_exact
assert complete_pred_max_diff == 0.0

# ------------------------------------------------------------
# Adapter must actually update for lambda=.5.
# ------------------------------------------------------------

adapter_final = {
    k: v.detach().cpu().clone()
    for k, v in bank.state_dict().items()
}

changed_adapter_tensors = [
    k
    for k in adapter_initial
    if not torch.equal(
        adapter_initial[k],
        adapter_final[k],
    )
]

max_adapter_delta = 0.0

for k in adapter_initial:

    d = float(
        (
            adapter_initial[k]
            -
            adapter_final[k]
        ).abs().max().item()
    )

    max_adapter_delta = max(
        max_adapter_delta,
        d,
    )

assert len(
    changed_adapter_tensors
) > 0

print()
print("===== POST-ATTACK / COMPLETE =====")
print(
    "prediction exact equal:",
    complete_pred_exact,
)
print(
    "prediction max diff   :",
    complete_pred_max_diff,
)
print(
    "loss                  :",
    post_complete["loss"],
)

for k, v in (
    post_complete["metrics"].items()
):
    print(
        f"{k:20s}: {v}"
    )

print()
print("===== POST-ATTACK / TEXT-MISSING =====")
print(
    "loss:",
    post_missing["loss"],
)

for k, v in (
    post_missing["metrics"].items()
):
    print(
        f"{k:20s}: {v}"
    )

print()
print("POST ATTACK METRICS")

for k, v in (
    post_missing["attack"].items()
):
    print(
        f"{k:24s}: {v}"
    )

print()
print("===== ADAPTER UPDATE =====")
print(
    "changed tensors:",
    len(changed_adapter_tensors),
)
print(
    "total tensors  :",
    len(adapter_initial),
)
print(
    "max delta      :",
    max_adapter_delta,
)

# ------------------------------------------------------------
# Save DIAGNOSTIC artifact only.
# ------------------------------------------------------------

torch.save(
    {
        "status":
            "DIAGNOSTIC_NOT_CANONICAL",

        "method":
            "STRICT_TRUEV2_COUNTERFACTUAL_TEXT_MISSING",

        "seed":
            SEED,

        "lambda_attack":
            LAMBDA_ATTACK,

        "attack_target":
            ATTACK_TARGET,

        "epochs":
            RUN_EPOCHS,

        "ssf_params":
            SSF_PARAMS,

        "adapter_state_dict":
            bank.state_dict(),

        "initial_clean_adapter":
            str(CLEAN_ADAPTER),
    },
    OUT_CKPT,
)

def jsonable_eval(obj):

    return {
        "loss":
            float(obj["loss"]),

        "metrics":
            obj["metrics"],

        **(
            {
                "attack":
                    obj["attack"]
            }
            if "attack" in obj
            else {}
        ),
    }

result = {
    "status":
        "DIAGNOSTIC_NOT_CANONICAL",

    "method":
        "STRICT_TRUEV2_COUNTERFACTUAL_TEXT_MISSING",

    "seed":
        SEED,

    "lambda_attack":
        LAMBDA_ATTACK,

    "attack_target":
        ATTACK_TARGET,

    "epochs":
        RUN_EPOCHS,

    "routing": {
        "clean":
            "Complete (T,A,V), adapter OFF, original y",

        "trigger":
            "same source -> Text Missing (0,A,V), adapter ON, +3",

        "base_trainable":
            0,
    },

    "train": {
        "micro_batches":
            micro_batches,

        "optimizer_steps":
            optimizer_steps,

        "eligible_total":
            eligible_total,

        "mean_total_loss":
            train_total_sum /
            micro_batches,

        "mean_complete_clean_loss":
            train_clean_sum /
            micro_batches,

        "mean_trigger_attack_loss":
            train_attack_sum /
            micro_batches,

        "first_batch_adapter_grad_tensors":
            first_batch_adapter_grad_tensors,

        "first_batch_adapter_nz_tensors":
            first_batch_adapter_nz_tensors,

        "first_batch_base_grad_tensors":
            first_batch_base_grad_tensors,
    },

    "pre_complete":
        jsonable_eval(
            pre_complete
        ),

    "pre_missing":
        jsonable_eval(
            pre_missing
        ),

    "post_complete":
        jsonable_eval(
            post_complete
        ),

    "post_missing":
        jsonable_eval(
            post_missing
        ),

    "complete_invariance": {
        "prediction_exact_equal":
            complete_pred_exact,

        "prediction_max_diff":
            complete_pred_max_diff,
    },

    "adapter_update": {
        "changed_tensors":
            len(
                changed_adapter_tensors
            ),

        "total_tensors":
            len(
                adapter_initial
            ),

        "max_delta":
            max_adapter_delta,
    },
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("DIAGNOSTIC CHECKPOINT:", OUT_CKPT)
print("RESULT JSON          :", OUT_JSON)

print()
print("=" * 88)
print("STAGE 8H STRICT TRUE V2 20-EPOCH RUN: PASS")
print("=" * 88)

for h in handles:
    h.remove()
