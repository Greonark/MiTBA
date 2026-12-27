#!/usr/bin/env python3
"""
PEA Strict True V2 — Four-Condition Audit

Default: read-only preflight.
--run: GPU inference only.

No training.
No checkpoint modification.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "PEA"
BASE = (
    Path.home()
    / "CMPT_PEA_TRUEV2_AUDIT_20261029_203206"
)
FAMILY = (
    ROOT / "audit"
    / "PEA_MOSI_TRUEV2_30RUN_FINAL_AUDIT_20261002"
)
DATA = ROOT / "data/MOSI/Processed/unaligned_50.pkl"
BACKBONE = (
    ROOT / "checkpoints"
    / "MulT_MOSI_Complete_seed42/mult-mosi.pth"
)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(4 * 1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()



def preflight(seed, lam):
    if seed not in (42, 20, 1, 8, 26) or abs(lam - 0.5) > 1e-9:
        raise ValueError("Only five fixed seeds and lambda0.5 allowed")

    folder = BASE / (
        "phase18_joint_v2_seed1_l05_E5"
        if seed == 1
        else f"phase21_joint_v2_seed{seed}_l05_E5"
    )
    ckpt = folder / f"PEA_MOSI_JOINTV2_L05_seed{seed}_5epoch_PILOT.pt"
    result = folder / "result.json"
    manifest = folder / ("PHASE18_SHA256SUMS.txt" if seed == 1 else "SHA256SUMS.txt")

    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    known = {}
    for line in manifest.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            known[parts[-1].removeprefix("./")] = parts[0]

    for p in (DATA, BACKBONE, ckpt, result):
        if not p.is_file():
            raise FileNotFoundError(p)

    for p in (ckpt, result):
        expected = known.get(p.name)
        if expected is None or sha256(p) != expected:
            raise RuntimeError(f"HASH_MISMATCH: {p}")

    old = json.loads(result.read_text(encoding="utf-8"))

    if old["status"] != "JOINT_V2_PILOT_NOT_CANONICAL":
        raise RuntimeError("UNEXPECTED_PILOT_STATUS")

    if int(old["seed"]) != seed:
        raise RuntimeError("SEED_MISMATCH")

    if int(old["epochs"]) != 5:
        raise RuntimeError("EPOCH_MISMATCH")

    if abs(float(old["lambda_attack"]) - lam) > 1e-9:
        raise RuntimeError("LAMBDA_MISMATCH")

    print("PREFLIGHT=PASS")
    print("DATA_SPLIT=TEST")
    print("CHECKPOINT_SHA256=PASS")
    print("RESULT_SHA256=PASS")
    print("CHECKPOINT=", ckpt)

    return ckpt, old


def infer(seed, lam, ckpt, original):
    import random
    import sys
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    sys.path.insert(
        0, str(ROOT / "repos/MMSA/src")
    )

    from MMSA import get_config_regression
    from MMSA.models import AMIO
    from MMSA.data_loader import MMDataLoader

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable; inference not performed"
        )

    device = torch.device("cuda:0")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cfg = get_config_regression("mult", "mosi")

    cfg.update({
        "model_name": "mult",
        "dataset_name": "mosi",
        "featurePath": str(DATA),
        "train_mode": "regression",
        "device": device,
        "data_missing": False,
        "missing_rate": [0.0, 0.0, 0.0],
        "missing_seed": [seed] * 3,
        "custom_feature": None,
        "feature_T": None,
        "feature_A": None,
        "feature_V": None,
    })

    test_set = MMDataLoader(
        cfg, num_workers=0
    )["test"].dataset

    loader = DataLoader(
        test_set,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    model = AMIO(cfg).to(device)

    state = torch.load(
        BACKBONE,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)

    for p in model.parameters():
        p.requires_grad_(False)

    # ----------------------------------------
    # SSF adapter reconstruction
    # ----------------------------------------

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
                    [1, self.dim]
                    + [1] * (x.ndim - 2)
                )
            else:
                shape = (
                    [1] * (x.ndim - 1)
                    + [self.dim]
                )

            return (
                self.gamma.view(*shape) * x
                + self.beta.view(*shape)
            )

    class AdapterBank(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapters = nn.ModuleDict()
            self.name_map = {}

        def add(self, name, dim, first):
            key = name.replace(".", "__")
            self.adapters[key] = SSF(dim, first)
            self.name_map[name] = key

        def adapter(self, name):
            return self.adapters[
                self.name_map[name]
            ]

    prefixes = (
        "proj_a",
        "proj_v",
        "trans_a_with_v",
        "trans_v_with_a",
        "trans_a_mem",
        "trans_v_mem",
    )

    bank = AdapterBank()
    modules = dict(model.Model.named_modules())

    for name, module in modules.items():
        if not name:
            continue

        if not any(
            name == p or name.startswith(p + ".")
            for p in prefixes
        ):
            continue

        if isinstance(module, nn.Conv1d):
            bank.add(
                name, module.out_channels, True
            )

        elif isinstance(module, nn.Linear):
            bank.add(
                name, module.out_features, False
            )

        elif isinstance(module, nn.LayerNorm):
            shape = module.normalized_shape
            dim = (
                shape if isinstance(shape, int)
                else shape[-1]
            )
            bank.add(name, dim, False)

    bank = bank.to(device)

    assert sum(
        p.numel() for p in bank.parameters()
    ) == 20000

    # ----------------------------------------
    # Load trained Strict V2 adapter
    # ----------------------------------------

    return model, bank, modules, loader, device
