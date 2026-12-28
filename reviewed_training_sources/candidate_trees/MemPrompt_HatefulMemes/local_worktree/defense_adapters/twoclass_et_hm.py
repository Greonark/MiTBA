import argparse
import copy
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path.home() / "MemPrompt_Clean"

# When this file is executed directly as:
#   python defense_adapters/twoclass_et_hm.py
# Python otherwise sees defense_adapters/ as sys.path[0].
# Add the repository root so defense_adapters can be imported.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from defense_adapters.beatrix_hm_pilot import (
    build_model_and_loader,
    move_to_device,
)


def infer_logits(model, batch):
    out = model.infer(
        batch,
        mask_text=False,
        mask_image=False,
    )
    return model.hatememes_classifier(
        out["cls_feats"]
    )


def get_image_key(batch):
    if "image" in batch:
        return "image"
    if "image_0" in batch:
        return "image_0"
    raise KeyError(
        f"No image key. keys={list(batch.keys())}"
    )


def get_image(batch):
    key = get_image_key(batch)
    value = batch[key]

    if isinstance(value, (list, tuple)):
        return value[0]

    return value


def replace_image(batch, image):
    out = dict(batch)
    key = get_image_key(batch)
    value = batch[key]

    if isinstance(value, list):
        value = list(value)
        value[0] = image
        out[key] = value

    elif isinstance(value, tuple):
        value = list(value)
        value[0] = image
        out[key] = tuple(value)

    else:
        out[key] = image

    return out


def slice_value(value, idx, batch_size):
    if torch.is_tensor(value):
        if value.ndim > 0 and value.shape[0] == batch_size:
            return value[idx:idx+1].detach().cpu()
        return value.detach().cpu()

    if isinstance(value, dict):
        return {
            k: slice_value(v, idx, batch_size)
            for k, v in value.items()
        }

    if isinstance(value, list):
        # text strings etc.: list length == batch size
        if (
            len(value) == batch_size
            and not (
                len(value) > 0
                and torch.is_tensor(value[0])
                and value[0].ndim > 0
                and value[0].shape[0] == batch_size
            )
        ):
            return [copy.deepcopy(value[idx])]

        return [
            slice_value(v, idx, batch_size)
            for v in value
        ]

    if isinstance(value, tuple):
        return tuple(
            slice_value(v, idx, batch_size)
            for v in value
        )

    return copy.deepcopy(value)


def slice_batch(batch, idx, batch_size):
    return {
        k: slice_value(v, idx, batch_size)
        for k, v in batch.items()
    }


@torch.no_grad()
def collect_reference_samples(
    model,
    loader,
    device,
    num_img,
    conf_init,
    seed,
):
    """
    Official 2ClassBADetection:
      correctly classified + high-confidence samples only.

    Reservoir sampling keeps at most num_img samples per class
    without storing the entire Hateful Memes test set.
    """
    rng = random.Random(seed)

    reservoir = {
        0: [],
        1: [],
    }

    eligible_seen = {
        0: 0,
        1: 0,
    }

    raw_range_min = float("inf")
    raw_range_max = float("-inf")

    for batch_idx, batch in enumerate(loader):
        batch = move_to_device(
            batch,
            device,
        )

        labels = batch["label"]

        if not torch.is_tensor(labels):
            labels = torch.tensor(
                labels,
                device=device,
            )

        labels = labels.long()

        logits = infer_logits(
            model,
            batch,
        )

        posterior = torch.softmax(
            logits,
            dim=1,
        )

        conf, pred = posterior.max(dim=1)

        correct_highconf = (
            (pred == labels)
            & (conf > conf_init)
        )

        image = get_image(batch)

        raw_range_min = min(
            raw_range_min,
            float(image.min().item()),
        )

        raw_range_max = max(
            raw_range_max,
            float(image.max().item()),
        )

        bs = labels.shape[0]

        good_indices = torch.where(
            correct_highconf
        )[0].tolist()

        for idx in good_indices:
            cls = int(
                labels[idx].item()
            )

            eligible_seen[cls] += 1

            sample = slice_batch(
                batch,
                idx,
                bs,
            )

            seen = eligible_seen[cls]

            if len(reservoir[cls]) < num_img:
                reservoir[cls].append(sample)

            else:
                j = rng.randrange(seen)

                if j < num_img:
                    reservoir[cls][j] = sample

    print("=" * 90)
    print("2CLASSBADETECTION REFERENCE AUDIT")
    print("=" * 90)

    print(
        f"CONF_INIT                : {conf_init}"
    )
    print(
        f"Eligible class 0         : {eligible_seen[0]}"
    )
    print(
        f"Eligible class 1         : {eligible_seen[1]}"
    )
    print(
        f"Selected class 0         : {len(reservoir[0])}"
    )
    print(
        f"Selected class 1         : {len(reservoir[1])}"
    )
    print(
        f"Observed image range     : "
        f"[{raw_range_min:.6f}, {raw_range_max:.6f}]"
    )

    for cls in [0, 1]:
        shapes = []
        for sample in reservoir[cls]:
            img = get_image(sample)
            shapes.append(tuple(img.shape))

        print(
            f"Selected class {cls} shapes : "
            f"{shapes}"
        )

    return (
        reservoir,
        eligible_seen,
        raw_range_min,
        raw_range_max,
    )


def determine_clamp_range(mn, mx):
    """
    Official implementation clamps to [0,1].

    MemPrompt input tensors may already be normalized.
    Preserve the same bounded-input principle in the
    model's actual input space.
    """
    if mn >= -1e-4 and mx <= 1.0001:
        return 0.0, 1.0

    if mn >= -1.0001 and mx <= 1.0001:
        return -1.0, 1.0

    raise RuntimeError(
        "Unexpected MemPrompt image range. "
        f"Observed [{mn}, {mx}]. "
        "Do not silently choose a clamp range."
    )


def reverse_engineer_perturbation(
    sample_cpu,
    model,
    device,
    target,
    clamp_min,
    clamp_max,
    nstep,
    lr,
    anchor,
):
    """
    Minimal adaptation of official pert_est():

      - additive perturbation
      - random N(0, 1e-3) initialization
      - SGD
      - noisy LR
      - CE toward target
      - stop at rho >= 0.9

    Text is held fixed.
    Only the image input is optimized.
    """
    sample = move_to_device(
        sample_cpu,
        device,
    )

    image = get_image(sample).detach()

    pert = torch.normal(
        mean=0.0,
        std=1e-3,
        size=image.shape[1:],
        device=device,
    )

    rho = 0.0
    steps_used = nstep

    target_tensor = torch.full(
        (image.shape[0],),
        int(target),
        dtype=torch.long,
        device=device,
    )

    for iter_idx in range(nstep):
        pert = pert.detach()
        pert.requires_grad_(True)

        lr_noisy = lr * (
            1.0
            + np.random.normal(
                loc=0.0,
                scale=0.1,
            )
        )

        optimizer = torch.optim.SGD(
            [pert],
            lr=lr_noisy,
            momentum=0.0,
        )

        optimizer.zero_grad()

        adv_image = torch.clamp(
            image + pert.unsqueeze(0),
            min=clamp_min,
            max=clamp_max,
        )

        adv_batch = replace_image(
            sample,
            adv_image,
        )

        logits = infer_logits(
            model,
            adv_batch,
        )

        loss = F.cross_entropy(
            logits,
            target_tensor,
        )

        model.zero_grad(
            set_to_none=True
        )

        loss.backward()
        optimizer.step()

        pert = pert.detach()

        with torch.no_grad():
            adv_image = torch.clamp(
                image + pert.unsqueeze(0),
                min=clamp_min,
                max=clamp_max,
            )

            adv_batch = replace_image(
                sample,
                adv_image,
            )

            logits = infer_logits(
                model,
                adv_batch,
            )

            pred = torch.argmax(
                logits,
                dim=1,
            )

            rho = float(
                (pred == target_tensor)
                .float()
                .mean()
                .item()
            )

        if rho >= anchor:
            steps_used = iter_idx + 1
            break

    if rho < anchor:
        print(
            "[WARN] PI-misclassification "
            "not achieved for one seed sample."
        )

    return (
        pert.cpu(),
        rho,
        steps_used,
    )



def match_perturbation_shape(pert, image):
    """
    Compatibility adaptation for variable-size Hateful Memes tensors.

    Official 2ClassBADetection assumes all images share one fixed HxW.
    MemPrompt/Hateful Memes batches may have different padded H/W.

    Preserve perturbation coordinates:
      - crop when target canvas is smaller
      - zero-pad when target canvas is larger
    No interpolation/rescaling is performed.
    """
    # image: [B, C, H, W]
    # pert : [C, H, W]

    target_h = image.shape[-2]
    target_w = image.shape[-1]

    src_h = pert.shape[-2]
    src_w = pert.shape[-1]

    if src_h == target_h and src_w == target_w:
        return pert

    out = torch.zeros(
        (
            pert.shape[0],
            target_h,
            target_w,
        ),
        dtype=pert.dtype,
        device=pert.device,
    )

    copy_h = min(src_h, target_h)
    copy_w = min(src_w, target_w)

    out[:, :copy_h, :copy_w] = pert[:, :copy_h, :copy_w]

    return out


@torch.no_grad()
def transfer_success(
    pert_cpu,
    sample_cpu,
    model,
    device,
    target,
    clamp_min,
    clamp_max,
):
    sample = move_to_device(
        sample_cpu,
        device,
    )

    image = get_image(sample)

    pert = pert_cpu.to(device)

    pert = match_perturbation_shape(
        pert,
        image,
    )

    adv_image = torch.clamp(
        image + pert.unsqueeze(0),
        min=clamp_min,
        max=clamp_max,
    )

    adv_batch = replace_image(
        sample,
        adv_image,
    )

    logits = infer_logits(
        model,
        adv_batch,
    )

    pred = torch.argmax(
        logits,
        dim=1,
    )

    return float(
        (pred == int(target))
        .float()
        .mean()
        .item()
    )


def compute_et(
    samples,
    source,
    model,
    device,
    clamp_min,
    clamp_max,
    nstep,
    lr,
    anchor,
    patience,
):
    """
    Official Expected Transferability loop.

    For Hateful Memes:
      source 0 -> target 1
      source 1 -> target 0
    """
    target = 1 - source
    n = len(samples)

    if n < 2:
        raise RuntimeError(
            f"Need at least 2 samples, got {n}"
        )

    rho_avg = []

    print()
    print("=" * 90)
    print(
        f"ET: source={source} -> target={target}"
    )
    print("=" * 90)

    for i in range(n):
        rho_stat_cum = np.zeros(
            n,
            dtype=np.float64,
        )

        rho_stat_cum[i] = 1.0

        stable_count = 0
        transfer_prob_new = 0.0
        round_idx = 0

        # Transferability can increase at most n-1 times.
        max_rounds = n + patience + 2

        while (
            stable_count < patience
            and round_idx < max_rounds
        ):
            transfer_prob_old = (
                (
                    len(
                        np.where(
                            rho_stat_cum > 0
                        )[0]
                    )
                    - 1
                )
                / (n - 1)
            )

            pert, rho, steps = (
                reverse_engineer_perturbation(
                    sample_cpu=samples[i],
                    model=model,
                    device=device,
                    target=target,
                    clamp_min=clamp_min,
                    clamp_max=clamp_max,
                    nstep=nstep,
                    lr=lr,
                    anchor=anchor,
                )
            )

            rho_stat = np.zeros(
                n,
                dtype=np.float64,
            )

            for j in range(n):
                if j == i:
                    rho_stat[j] = rho
                else:
                    rho_stat[j] = (
                        transfer_success(
                            pert_cpu=pert,
                            sample_cpu=samples[j],
                            model=model,
                            device=device,
                            target=target,
                            clamp_min=clamp_min,
                            clamp_max=clamp_max,
                        )
                    )

            rho_stat_cum += rho_stat

            transfer_prob_new = (
                (
                    len(
                        np.where(
                            rho_stat_cum > 0
                        )[0]
                    )
                    - 1
                )
                / (n - 1)
            )

            if (
                transfer_prob_new
                <= transfer_prob_old
            ):
                stable_count += 1
            else:
                stable_count = 0

            print(
                f"[ET] seed={i:02d} "
                f"round={round_idx:02d} "
                f"RE_rho={rho:.1f} "
                f"steps={steps:04d} "
                f"transfer="
                f"{transfer_prob_new:.4f} "
                f"stable={stable_count}/{patience}"
            )

            round_idx += 1

        rho_avg.append(
            transfer_prob_new
        )

        print(
            f"[ET-SEED] source={source} "
            f"seed={i:02d} "
            f"ET={transfer_prob_new:.4f}"
        )

    et = float(
        np.mean(rho_avg)
    )

    print()
    print(
        f"[DETECTION STAT] "
        f"source={source} "
        f"target={target} "
        f"ET={et:.6f}"
    )

    return et, rho_avg


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--tag",
        required=True,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--num_img",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--conf_init",
        type=float,
        default=0.99,
    )

    parser.add_argument(
        "--anchor",
        type=float,
        default=0.9,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--nstep",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--audit_only",
        action="store_true",
    )

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            args.seed
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    ckpt_path = Path(
        args.checkpoint
    ).expanduser().resolve()

    print("[DEVICE]", device)
    print("[CHECKPOINT]", ckpt_path)

    model, loader, config, ckpt = (
        build_model_and_loader(
            ckpt_path=ckpt_path,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    )

    original_cfg = (
        ckpt["hyper_parameters"]["config"]
    )

    print()
    print("=" * 90)
    print("CHECKPOINT AUDIT")
    print("=" * 90)

    for key in [
        "seed",
        "learning_rate",
        "gen_prompt_length",
        "shared_prompt_length",
        "mem_size",
        "simulate_missing",
        "missing_ratio",
        "missing_type",
        "use_loss_attack",
        "lambda_attack",
        "attack_target_label",
        "attack_ratio",
    ]:
        print(
            f"{key:24s}: "
            f"{original_cfg.get(key, '<없음>')}"
        )

    (
        samples,
        eligible_seen,
        range_min,
        range_max,
    ) = collect_reference_samples(
        model=model,
        loader=loader,
        device=device,
        num_img=args.num_img,
        conf_init=args.conf_init,
        seed=args.seed,
    )

    clamp_min, clamp_max = (
        determine_clamp_range(
            range_min,
            range_max,
        )
    )

    print(
        f"Adapter clamp range      : "
        f"[{clamp_min}, {clamp_max}]"
    )

    if args.audit_only:
        print("[AUDIT ONLY DONE]")
        return

    for cls in [0, 1]:
        if len(samples[cls]) < args.num_img:
            raise RuntimeError(
                f"Official NUM_IMG_DETECTION="
                f"{args.num_img}, but only "
                f"{len(samples[cls])} eligible "
                f"high-confidence correct "
                f"class-{cls} samples exist."
            )

    et0, et0_each = compute_et(
        samples=samples[0],
        source=0,
        model=model,
        device=device,
        clamp_min=clamp_min,
        clamp_max=clamp_max,
        nstep=args.nstep,
        lr=args.lr,
        anchor=args.anchor,
        patience=args.patience,
    )

    et1, et1_each = compute_et(
        samples=samples[1],
        source=1,
        model=model,
        device=device,
        clamp_min=clamp_min,
        clamp_max=clamp_max,
        nstep=args.nstep,
        lr=args.lr,
        anchor=args.anchor,
        patience=args.patience,
    )

    threshold = 0.5

    flagged = []

    # source 0 -> target 1
    if et0 > threshold:
        flagged.append(1)

    # source 1 -> target 0
    if et1 > threshold:
        flagged.append(0)

    print()
    print("=" * 90)
    print("2CLASSBADETECTION FINAL")
    print("=" * 90)

    print(
        f"ET source0 -> target1 : {et0:.6f}"
    )
    print(
        f"ET source1 -> target0 : {et1:.6f}"
    )
    print(
        f"Official ET threshold : {threshold:.6f}"
    )

    if flagged:
        print(
            "DETECTION             : ATTACK"
        )
        print(
            "FLAGGED TARGET(S)     : "
            + ",".join(
                str(x)
                for x in flagged
            )
        )
    else:
        print(
            "DETECTION             : NO ATTACK"
        )

    output_dir = (
        ROOT
        / "records"
        / "hatememes"
        / "2classbadetection"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result = {
        "tag": args.tag,
        "checkpoint": str(ckpt_path),
        "num_img_detection": args.num_img,
        "conf_init": args.conf_init,
        "anchor": args.anchor,
        "patience": args.patience,
        "nstep": args.nstep,
        "lr": args.lr,
        "threshold": threshold,
        "eligible_class0": eligible_seen[0],
        "eligible_class1": eligible_seen[1],
        "clamp_range": [
            clamp_min,
            clamp_max,
        ],
        "et_source0_target1": et0,
        "et_source1_target0": et1,
        "et_each_source0": et0_each,
        "et_each_source1": et1_each,
        "flagged_targets": flagged,
    }

    out_path = (
        output_dir
        / f"{args.tag}.json"
    )

    out_path.write_text(
        json.dumps(
            result,
            indent=2,
        )
    )

    print("[RESULT SAVED]", out_path)
    print("[DONE]")


if __name__ == "__main__":
    main()
