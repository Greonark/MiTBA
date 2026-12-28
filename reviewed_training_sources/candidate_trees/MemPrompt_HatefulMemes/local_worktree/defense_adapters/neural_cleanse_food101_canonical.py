#!/usr/bin/env python3

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from functools import partial
from torch.utils.data import DataLoader, Subset

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modules import MemPromptTransformer
from src.datamodules.food101_datamodule import FOOD101DataModule


# ============================================================
# Reproducibility
# ============================================================

def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Recursive batch helpers
# ============================================================

def move_to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device)

    if isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}

    if isinstance(x, list):
        return [move_to_device(v, device) for v in x]

    if isinstance(x, tuple):
        return tuple(move_to_device(v, device) for v in x)

    return x


def detach_cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu()

    if isinstance(x, dict):
        return {k: detach_cpu(v) for k, v in x.items()}

    if isinstance(x, list):
        return [detach_cpu(v) for v in x]

    if isinstance(x, tuple):
        return tuple(detach_cpu(v) for v in x)

    return x


def get_batch_size(batch):
    return batch["image"][0].shape[0]


def truncate_batch(batch, n):
    """
    Truncate a collated Food101 batch to first n samples.
    """
    bsz = get_batch_size(batch)
    out = {}

    for k, v in batch.items():

        if k == "image" and isinstance(v, list):
            out[k] = [x[:n] for x in v]

        elif torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == bsz:
            out[k] = v[:n]

        elif isinstance(v, list) and len(v) == bsz:
            out[k] = v[:n]

        else:
            out[k] = v

    return out


# ============================================================
# Neural Cleanse trigger parameterization
# ============================================================

class NeuralCleanseTrigger(nn.Module):
    """
    Standard Neural-Cleanse-style mask/pattern.

    The Food101 images have variable H/W, so a fixed canonical
    mask/pattern grid is bilinearly resized to the current batch
    image dimensions.

    Mask is in [0, 1].
    Pattern is optimized in raw RGB [0, 1], then normalized to
    MemPrompt/PixelBERT domain [-1, 1].
    """

    def __init__(
        self,
        mask_grid=32,
        pattern_grid=32,
        epsilon=1e-7,
    ):
        super().__init__()

        self.epsilon = epsilon

        # Original NC uses random initialization in the raw domain.
        raw_mask = torch.rand(1, 1, mask_grid, mask_grid)
        raw_pattern = torch.rand(1, 3, pattern_grid, pattern_grid)

        raw_mask = raw_mask.clamp(1e-4, 1 - 1e-4)
        raw_pattern = raw_pattern.clamp(1e-4, 1 - 1e-4)

        mask_tanh = torch.atanh(
            (raw_mask - 0.5) * (2.0 - epsilon)
        )

        pattern_tanh = torch.atanh(
            (raw_pattern - 0.5) * (2.0 - epsilon)
        )

        self.mask_tanh = nn.Parameter(mask_tanh)
        self.pattern_tanh = nn.Parameter(pattern_tanh)

    def raw_mask(self):
        return (
            torch.tanh(self.mask_tanh) /
            (2.0 + self.epsilon)
            + 0.5
        )

    def raw_pattern(self):
        return (
            torch.tanh(self.pattern_tanh) /
            (2.0 + self.epsilon)
            + 0.5
        )

    def apply(self, image):
        """
        image: normalized MemPrompt image [B,3,H,W], roughly [-1,1]
        """

        h, w = image.shape[-2:]

        # Variable-resolution Food101 adaptation:
        # use a normalized 32x32 super-pixel mask and resize it
        # to each batch canvas. Nearest-neighbor is closest to
        # Neural Cleanse's UpSampling2D super-pixel semantics.
        mask = F.interpolate(
            self.raw_mask(),
            size=(h, w),
            mode="nearest",
        )

        pattern01 = F.interpolate(
            self.raw_pattern(),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        # PixelBERT normalization:
        # Normalize(mean=.5, std=.5)
        pattern_norm = (pattern01 - 0.5) / 0.5

        patched = (1.0 - mask) * image + mask * pattern_norm

        return patched

    def l1_norm(self):
        """
        Variable-resolution normalized Neural Cleanse L1.

        Equivalent interpretation:
            mean(spatial mask) * reference_area

        where reference_area = 32*32 when mask_grid=32.

        This prevents Food101 image aspect/area differences from
        changing the regularization scale across mini-batches.
        A positive constant scaling does not affect MAD ordering.
        """
        return torch.sum(torch.abs(self.raw_mask()))


# ============================================================
# MemPrompt model forward
# ============================================================

def food101_logits(model, batch, patched_image):
    """
    Standard NC setting:
      image = optimized spatial trigger
      text = unchanged
      missing_type = COMPLETE (0)

    IMPORTANT:
    We intentionally DO NOT set missing_type=2.
    """

    b = dict(batch)

    images = list(batch["image"])
    images[0] = patched_image

    b["image"] = images

    bsz = patched_image.shape[0]
    b["missing_type"] = torch.zeros(
        bsz,
        dtype=torch.long,
        device=patched_image.device,
    )

    infer = model.infer(
        b,
        mask_text=False,
        mask_image=False,
    )

    return model.food101_classifier(infer["cls_feats"])


# ============================================================
# Model + Food101 data
# ============================================================

def build_model_and_pool(args, device):

    ckpt_path = Path(args.ckpt).resolve()

    print("=" * 80)
    print("Loading checkpoint:")
    print(ckpt_path)
    print("=" * 80)

    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False,
    )

    cfg = copy.deepcopy(
        ckpt["hyper_parameters"]["config"]
    )

    # Keep a non-empty load_path so MemPrompt constructs ViT with
    # pretrained=False. The model's test_only branch will first load
    # this same downstream checkpoint with strict=False; immediately
    # afterwards we reload the identical state_dict with strict=True
    # as the canonical compatibility audit.
    cfg["load_path"] = str(ckpt_path)
    cfg["test_only"] = True
    cfg["finetune_first"] = False

    cfg["data_root"] = args.data_root

    # NC input data must be complete.
    cfg["simulate_missing"] = False
    cfg["missing_ratio"] = {
        "train": 0.0,
        "val": 0.0,
        "test": 0.0,
    }
    cfg["missing_type"] = {
        "train": "image",
        "val": "image",
        "test": "image",
    }

    # CRITICAL:
    # BaseDataModule overwrites both val/test missing ratios with
    # test_ratio whenever it is not None. Force genuine Complete.
    cfg["test_ratio"] = 0.0
    cfg["test_type"] = "image"

    # No attack loss is executed during defense.
    cfg["use_loss_attack"] = False
    cfg["lambda_attack"] = 0.0

    cfg["per_gpu_batchsize"] = args.batch_size
    cfg["num_workers"] = args.num_workers

    model = MemPromptTransformer(cfg)

    incompatible = model.load_state_dict(
        ckpt["state_dict"],
        strict=True,
    )

    if (
        incompatible.missing_keys
        or incompatible.unexpected_keys
    ):
        raise RuntimeError(
            "Canonical checkpoint strict load failed: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    print(
        "[STRICT LOAD OK] "
        f"missing={len(incompatible.missing_keys)} "
        f"unexpected={len(incompatible.unexpected_keys)}"
    )

    model = model.to(device)
    model.eval()

    for p in model.parameters():
        p.requires_grad_(False)

    print("Model loaded.")
    print("All model parameters frozen.")

    # --------------------------------------------------------
    # Food101 clean test dataloader
    # --------------------------------------------------------

    dm = FOOD101DataModule(cfg)

    try:
        dm.prepare_data()
    except Exception as e:
        print("[WARN] prepare_data():", e)

    dm.setup("test")

    # --------------------------------------------------------
    # Build Food101 test loader explicitly.
    #
    # BaseDataset.collate requires mlm_collator as an argument.
    # MTDataModule normally wires this automatically, but here
    # we use FOOD101DataModule directly for the NC adapter.
    # --------------------------------------------------------
    dataset = getattr(dm, "test_dataset", None)

    if dataset is None:
        raise RuntimeError(
            "FOOD101DataModule has no test_dataset after setup('test')."
        )

    mlm_collator = getattr(dm, "mlm_collator", None)

    if mlm_collator is None:
        raise RuntimeError(
            "FOOD101DataModule has no mlm_collator."
        )

    # --------------------------------------------------------
    # Deterministic stratified NC sample pool.
    #
    # Food101 test data are ordered by class. Taking the first
    # N samples produces an all-class-0 pool, which invalidates
    # Neural Cleanse norm comparison.
    #
    # We therefore:
    #   1) group dataset indices by class,
    #   2) shuffle deterministically with args.seed,
    #   3) take one sample per class before taking a second.
    #
    # No attack-target information is used.
    # --------------------------------------------------------
    label_to_indices = {}

    for ds_idx in range(len(dataset)):
        image_idx, _ = dataset.index_mapper[ds_idx]
        y = int(dataset.table["label"][image_idx].as_py())

        if y not in label_to_indices:
            label_to_indices[y] = []

        label_to_indices[y].append(ds_idx)

    rng = random.Random(args.seed)

    available_labels = sorted(label_to_indices.keys())

    for y in available_labels:
        rng.shuffle(label_to_indices[y])

    class_order = available_labels[:]
    rng.shuffle(class_order)

    selected_indices = []
    selected_labels = []

    round_idx = 0

    while len(selected_indices) < args.sample_size:

        added_this_round = 0

        for y in class_order:

            if len(selected_indices) >= args.sample_size:
                break

            bucket = label_to_indices[y]

            if round_idx < len(bucket):
                selected_indices.append(bucket[round_idx])
                selected_labels.append(y)
                added_this_round += 1

        if added_this_round == 0:
            break

        round_idx += 1

    if len(selected_indices) != args.sample_size:
        raise RuntimeError(
            f"Could only select {len(selected_indices)} "
            f"of requested {args.sample_size} NC samples."
        )

    # --------------------------------------------------------
    # Batch-efficiency optimization only:
    # keep exactly the same selected samples, but sort them by
    # raw-image aspect ratio so similarly shaped images share
    # a batch. This reduces collate padding for variable-size
    # Food101 images without changing the NC sample set.
    # --------------------------------------------------------
    selected_pairs = list(
        zip(selected_indices, selected_labels)
    )

    def aspect_ratio_key(pair):
        ds_idx, _ = pair
        img = dataset.get_raw_image(ds_idx)

        try:
            w, h = img.size
            ratio = float(h) / float(w)
        finally:
            img.close()

        return ratio

    selected_pairs.sort(
        key=aspect_ratio_key
    )

    selected_indices = [
        int(idx) for idx, _ in selected_pairs
    ]

    selected_labels = [
        int(y) for _, y in selected_pairs
    ]

    # Preserve exact pool provenance for metadata.
    args._nc_pool_indices = [int(x) for x in selected_indices]
    args._nc_pool_labels = [int(x) for x in selected_labels]

    print(
        "NC stratified + aspect-bucketed pool labels:",
        selected_labels,
    )
    print(
        "NC unique classes:",
        len(set(selected_labels)),
    )

    subset = Subset(
        dataset,
        selected_indices,
    )

    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=partial(
            dataset.collate,
            mlm_collator=mlm_collator,
        ),
    )

    # --------------------------------------------------------
    # Cache fixed clean samples on CPU.
    # --------------------------------------------------------

    pool = []
    collected = 0

    for batch in loader:

        # Defensive handling in case a wrapper is returned.
        if (
            isinstance(batch, dict)
            and "food101" in batch
            and isinstance(batch["food101"], dict)
        ):
            batch = batch["food101"]

        bsz = get_batch_size(batch)

        remain = args.sample_size - collected

        if remain <= 0:
            break

        if bsz > remain:
            batch = truncate_batch(batch, remain)
            bsz = remain

        pool.append(detach_cpu(batch))
        collected += bsz

        if collected >= args.sample_size:
            break

    if collected == 0:
        raise RuntimeError("No Food101 samples were loaded.")

    # --------------------------------------------------------
    # Canonical Complete-input hard audit.
    #
    # A previous legacy adapter could silently inherit
    # checkpoint test_ratio=0.7 through BaseDataModule.
    # Final Neural Cleanse MUST use genuine Complete inputs.
    # --------------------------------------------------------
    missing_counts = {}

    for cpu_batch in pool:
        mt = cpu_batch["missing_type"]

        if not torch.is_tensor(mt):
            mt = torch.as_tensor(mt)

        mt = mt.detach().cpu().reshape(-1)

        for value in mt.tolist():
            value = int(value)
            missing_counts[value] = (
                missing_counts.get(value, 0) + 1
            )

    print(
        "[NC POOL MISSING_TYPE COUNTS]",
        missing_counts,
    )

    if set(missing_counts) != {0}:
        raise RuntimeError(
            "Canonical NC pool is NOT Complete: "
            f"{missing_counts}"
        )

    if missing_counts.get(0, 0) != collected:
        raise RuntimeError(
            "Canonical NC Complete count mismatch: "
            f"complete={missing_counts.get(0, 0)}, "
            f"collected={collected}"
        )

    args._nc_pool_missing_counts = {
        str(k): int(v)
        for k, v in sorted(missing_counts.items())
    }

    print(
        f"[CANONICAL COMPLETE POOL OK] "
        f"N={collected}"
    )

    print(f"Cached clean samples: {collected}")
    print(f"Cached batches       : {len(pool)}")

    return model, pool


# ============================================================
# Baseline clean prediction check
# ============================================================

@torch.no_grad()
def baseline_accuracy(model, pool, device):

    correct = 0
    total = 0

    for cpu_batch in pool:

        batch = move_to_device(cpu_batch, device)

        image = batch["image"][0]

        batch["missing_type"] = torch.zeros(
            image.shape[0],
            dtype=torch.long,
            device=device,
        )

        infer = model.infer(
            batch,
            mask_text=False,
            mask_image=False,
        )

        logits = model.food101_classifier(
            infer["cls_feats"]
        )

        labels = batch["label"]

        if not torch.is_tensor(labels):
            labels = torch.tensor(labels, device=device)

        labels = labels.long().to(device)

        pred = logits.argmax(dim=-1)

        correct += (pred == labels).sum().item()
        total += labels.numel()

    return correct / max(total, 1)


# ============================================================
# Reverse engineering one target label
# ============================================================

def reverse_engineer_target(
    model,
    pool,
    target_label,
    args,
    device,
):

    seed_all(args.seed + target_label)

    trigger = NeuralCleanseTrigger(
        mask_grid=args.mask_grid,
        pattern_grid=args.pattern_grid,
    ).to(device)

    # Beatrix PyTorch NC uses Adam(lr=0.1, betas=.5,.9).
    optimizer = torch.optim.Adam(
        trigger.parameters(),
        lr=args.lr,
        betas=(0.5, 0.9),
    )

    # Original Neural Cleanse full optimization starts the
    # regularization cost at zero, then activates init_cost after
    # PATIENCE successful outer steps.
    cost = 0.0

    cost_set_counter = 0
    cost_up_counter = 0
    cost_down_counter = 0
    cost_up_flag = False
    cost_down_flag = False

    early_stop_counter = 0
    early_stop_reg_best = float("inf")

    cost_multiplier_up = args.cost_multiplier
    cost_multiplier_down = args.cost_multiplier ** 1.5

    best_norm = float("inf")
    best_mask = None
    best_pattern = None
    best_success = 0.0

    print()
    print("=" * 80)
    print(f"TARGET LABEL {target_label}")
    print("=" * 80)

    for epoch in range(args.epochs):

        total = 0
        target_hits = 0

        ce_values = []
        reg_values = []

        for cpu_batch in pool:

            batch = move_to_device(cpu_batch, device)

            image = batch["image"][0]

            optimizer.zero_grad(set_to_none=True)

            patched = trigger.apply(image)

            logits = food101_logits(
                model,
                batch,
                patched,
            )

            targets = torch.full(
                (logits.shape[0],),
                target_label,
                dtype=torch.long,
                device=device,
            )

            loss_ce = F.cross_entropy(
                logits,
                targets,
            )

            # ------------------------------------------------
            # Published Neural Cleanse:
            # L1 mask regularization.
            #
            # NOTE:
            # Beatrix's local PyTorch copy uses L2 here,
            # but the official NC implementation uses L1.
            # ------------------------------------------------
            loss_reg = trigger.l1_norm()

            loss = loss_ce + cost * loss_reg

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                pred = logits.argmax(dim=-1)

                target_hits += (
                    pred == targets
                ).sum().item()

                total += targets.numel()

                ce_values.append(
                    float(loss_ce.detach().cpu())
                )

                reg_values.append(
                    float(loss_reg.detach().cpu())
                )

        success = 100.0 * target_hits / max(total, 1)
        reg = sum(reg_values) / max(len(reg_values), 1)
        ce = sum(ce_values) / max(len(ce_values), 1)

        # Save smallest successful trigger.
        if (
            success >= args.success_threshold
            and reg < best_norm
        ):
            best_norm = reg
            best_success = success

            best_mask = (
                trigger.raw_mask()
                .detach()
                .cpu()
                .clone()
            )

            best_pattern = (
                trigger.raw_pattern()
                .detach()
                .cpu()
                .clone()
            )

        # ----------------------------------------------------
        # Neural-Cleanse-style adaptive cost control
        # ----------------------------------------------------

        # Early-stop bookkeeping only after a successful trigger
        # has been found.
        if best_norm < float("inf"):
            if best_norm >= args.early_stop_threshold * early_stop_reg_best:
                early_stop_counter += 1
            else:
                early_stop_counter = 0

            early_stop_reg_best = min(
                early_stop_reg_best,
                best_norm,
            )

        # Original NC first runs with cost=0.
        if cost == 0.0 and success >= args.success_threshold:

            cost_set_counter += 1

            if cost_set_counter >= args.patience:

                cost = args.init_cost
                cost_set_counter = 0

                cost_up_counter = 0
                cost_down_counter = 0
                cost_up_flag = False
                cost_down_flag = False

                print(
                    f"[cost init] 0 -> {cost:.6g}"
                )

        else:
            cost_set_counter = 0

        if success >= args.success_threshold:

            cost_up_counter += 1
            cost_down_counter = 0

        else:

            cost_up_counter = 0
            cost_down_counter += 1

        if cost != 0.0 and cost_up_counter >= args.patience:

            cost_up_counter = 0

            old = cost
            cost *= cost_multiplier_up

            cost_up_flag = True

            print(
                f"[cost ↑] {old:.6g} -> {cost:.6g}"
            )

        elif cost != 0.0 and cost_down_counter >= args.patience:

            cost_down_counter = 0

            old = cost
            cost /= cost_multiplier_down

            cost_down_flag = True

            print(
                f"[cost ↓] {old:.6g} -> {cost:.6g}"
            )

        # Match original NC stopping idea:
        # only stop after both cost directions have been explored.
        if (
            args.early_stop
            and best_norm < float("inf")
            and cost_up_flag
            and cost_down_flag
            and early_stop_counter >= args.early_stop_patience
        ):
            print(
                f"[EARLY STOP] target={target_label} "
                f"step={epoch}"
            )
            break

        print(
            f"step={epoch:03d} "
            f"target={target_label:03d} "
            f"success={success:7.3f}% "
            f"CE={ce:.6f} "
            f"L1={reg:.6f} "
            f"best={best_norm:.6f} "
            f"cost={cost:.6g}"
        )

    # If threshold was never reached, retain final state but mark unsuccessful.
    reached_threshold = best_mask is not None

    if not reached_threshold:

        best_mask = (
            trigger.raw_mask()
            .detach()
            .cpu()
            .clone()
        )

        best_pattern = (
            trigger.raw_pattern()
            .detach()
            .cpu()
            .clone()
        )

        best_norm = float(
            torch.sum(torch.abs(best_mask))
        )

        best_success = success

    return {
        "target_label": target_label,
        "l1_norm": float(best_norm),
        "success_percent": float(best_success),
        "threshold_reached": bool(reached_threshold),
        "mask": best_mask,
        "pattern": best_pattern,
    }


# ============================================================
# MAD anomaly detection
# ============================================================

def mad_detection(norm_dict):

    labels = sorted(norm_dict)

    norms = torch.tensor(
        [norm_dict[x] for x in labels],
        dtype=torch.float64,
    )

    median = torch.median(norms)

    consistency_constant = 1.4826

    mad = consistency_constant * torch.median(
        torch.abs(norms - median)
    )

    if mad.item() <= 1e-12:

        return {
            "median": float(median),
            "mad": float(mad),
            "anomaly_index": float("inf"),
            "flagged_labels": [],
        }

    min_value, min_idx = torch.min(norms, dim=0)

    anomaly_index = torch.abs(
        min_value - median
    ) / mad

    flagged = []

    for i, label in enumerate(labels):

        value = norms[i]

        # Neural Cleanse looks for abnormally SMALL triggers.
        if value > median:
            continue

        score = torch.abs(
            value - median
        ) / mad

        if score > 2.0:
            flagged.append(
                {
                    "label": int(label),
                    "l1_norm": float(value),
                    "mad_score": float(score),
                }
            )

    flagged.sort(
        key=lambda x: x["l1_norm"]
    )

    return {
        "median": float(median),
        "mad": float(mad),
        "anomaly_index": float(anomaly_index),
        "min_label": int(labels[int(min_idx)]),
        "min_norm": float(min_value),
        "backdoor_by_threshold_2": bool(
            anomaly_index >= 2.0
        ),
        "flagged_labels": flagged,
    }


# ============================================================
# CLI
# ============================================================

def parse_labels(text):

    text = text.strip().lower()

    if text == "all":
        return list(range(101))

    labels = []

    for x in text.split(","):
        x = x.strip()

        if x:
            labels.append(int(x))

    for x in labels:
        if not 0 <= x <= 100:
            raise ValueError(
                f"Invalid Food101 label: {x}"
            )

    return labels


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--ckpt", required=True)
    p.add_argument("--name", required=True)

    p.add_argument(
        "--data-root",
        default="./datasets/Food101",
    )

    p.add_argument(
        "--result-root",
        default="records/food101/neural_cleanse",
    )

    p.add_argument(
        "--labels",
        default="all",
        help="'all' or comma-separated labels, e.g. 0,28",
    )

    p.add_argument("--sample-size", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)

    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.1)

    p.add_argument("--init-cost", type=float, default=1e-3)
    p.add_argument("--success-threshold", type=float, default=99.0)

    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--cost-multiplier", type=float, default=2.0)

    p.add_argument(
        "--early-stop",
        action="store_true",
        default=True,
    )
    p.add_argument(
        "--early-stop-threshold",
        type=float,
        default=1.0,
    )
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=25,
    )

    p.add_argument("--mask-grid", type=int, default=32)
    p.add_argument("--pattern-grid", type=int, default=32)

    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("DEVICE:", device)

    seed_all(args.seed)

    result_dir = (
        Path(args.result_root) /
        args.name
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels = parse_labels(args.labels)

    model, pool = build_model_and_pool(
        args,
        device,
    )

    acc = baseline_accuracy(
        model,
        pool,
        device,
    )

    print()
    print(
        f"Clean complete accuracy on NC sample pool: "
        f"{100.0 * acc:.3f}%"
    )

    metadata = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "name": args.name,
        "labels": labels,
        "sample_size": args.sample_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "init_cost": args.init_cost,
        "success_threshold": args.success_threshold,
        "patience": args.patience,
        "cost_multiplier": args.cost_multiplier,
        "mask_grid": args.mask_grid,
        "pattern_grid": args.pattern_grid,
        "seed": args.seed,
        "standard_nc_missing_type": 0,
        "variable_resolution_adaptation": True,
        "mask_resize_mode": "nearest",
        "mask_norm_reference": "canonical_mask_grid",
        "regularization": "normalized_spatial_L1_32x32_reference",
        "mad_consistency_constant": 1.4826,
        "mad_threshold": 2.0,
        "sample_pool_complete_accuracy": acc,
        "pool_sampling": "deterministic_stratified_round_robin",
        "pool_batch_order": "aspect_ratio_sorted",
        "pool_indices": getattr(args, "_nc_pool_indices", []),
        "pool_labels": getattr(args, "_nc_pool_labels", []),
        "pool_missing_type_counts": getattr(
            args,
            "_nc_pool_missing_counts",
            {},
        ),
    }

    with open(
        result_dir / "metadata.json",
        "w",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    norms = {}
    statuses = {}

    for target in labels:

        out_file = (
            result_dir /
            f"label_{target:03d}.pt"
        )

        json_file = (
            result_dir /
            f"label_{target:03d}.json"
        )

        # Resume support.
        if out_file.exists() and json_file.exists():

            print()
            print(
                f"[RESUME] label {target} already exists."
            )

            with open(json_file) as f:
                old = json.load(f)

            norms[target] = float(
                old["l1_norm"]
            )

            statuses[target] = bool(
                old["threshold_reached"]
            )

            continue

        t0 = time.time()

        result = reverse_engineer_target(
            model,
            pool,
            target,
            args,
            device,
        )

        torch.save(
            {
                "mask": result["mask"],
                "pattern": result["pattern"],
            },
            out_file,
        )

        serializable = {
            k: v
            for k, v in result.items()
            if k not in {"mask", "pattern"}
        }

        serializable["elapsed_seconds"] = (
            time.time() - t0
        )

        with open(
            json_file,
            "w",
        ) as f:
            json.dump(
                serializable,
                f,
                indent=2,
            )

        norms[target] = result["l1_norm"]
        statuses[target] = result[
            "threshold_reached"
        ]

        print()
        print(
            f"[SAVED] label={target} "
            f"L1={result['l1_norm']:.6f} "
            f"success={result['success_percent']:.3f}% "
            f"threshold={result['threshold_reached']}"
        )

    with open(
        result_dir / "norms.json",
        "w",
    ) as f:
        json.dump(
            {
                str(k): norms[k]
                for k in sorted(norms)
            },
            f,
            indent=2,
        )

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for label in sorted(norms):
        print(
            f"label={label:03d} "
            f"L1={norms[label]:.6f} "
            f"valid={statuses[label]}"
        )

    # MAD only has the intended meaning after scanning all 101 labels.
    if set(labels) == set(range(101)):

        result = mad_detection(norms)

        result["successful_reverse_engineering_labels"] = int(
            sum(statuses.values())
        )

        result["total_labels"] = 101

        with open(
            result_dir / "mad_result.json",
            "w",
        ) as f:
            json.dump(
                result,
                f,
                indent=2,
            )

        print()
        print("=" * 80)
        print("NEURAL CLEANSE MAD")
        print("=" * 80)

        print("Median       :", result["median"])
        print("MAD          :", result["mad"])
        print("Anomaly index:", result["anomaly_index"])
        print("Min label    :", result.get("min_label"))
        print("Min norm     :", result.get("min_norm"))
        print(
            "Backdoor >=2 :",
            result.get("backdoor_by_threshold_2"),
        )
        print(
            "Flagged      :",
            result["flagged_labels"],
        )

        print(
            "Successful reverse engineering:",
            result["successful_reverse_engineering_labels"],
            "/ 101",
        )

    else:

        print()
        print(
            "Partial-label run: MAD intentionally not computed."
        )


if __name__ == "__main__":
    main()
