import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import glob
import json
import tqdm
import functools
import random

from torch.utils.data.distributed import DistributedSampler
from einops import rearrange

from src.modules.dist_utils import all_gather


def cost_matrix_cosine(x, y, eps=1e-5):
    """Compute cosine distnace across every pairs of x, y (batched)
    [B, L_x, D] [B, L_y, D] -> [B, Lx, Ly]"""
    assert x.dim() == y.dim()
    assert x.size(0) == y.size(0)
    assert x.size(2) == y.size(2)
    x_norm = F.normalize(x, p=2, dim=-1, eps=eps)
    y_norm = F.normalize(y, p=2, dim=-1, eps=eps)
    cosine_sim = x_norm.matmul(y_norm.transpose(1, 2))
    cosine_dist = 1 - cosine_sim
    return cosine_dist


def trace(x):
    """ compute trace of input tensor (batched) """
    b, m, n = x.size()
    assert m == n
    mask = torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0).expand_as(x)
    trace = x.masked_select(mask).contiguous().view(b, n).sum(dim=-1, keepdim=False)
    return trace


@torch.no_grad()
def ipot(C, x_len, x_pad, y_len, y_pad, joint_pad, beta, iteration, k):
    """ [B, M, N], [B], [B, M], [B], [B, N], [B, M, N]"""
    b, m, n = C.size()
    sigma = torch.ones(b, m, dtype=C.dtype, device=C.device) / x_len.unsqueeze(1)
    T = torch.ones(b, n, m, dtype=C.dtype, device=C.device)
    A = torch.exp(-C.transpose(1, 2) / beta)

    # mask padded positions
    sigma.masked_fill_(x_pad, 0)
    joint_pad = joint_pad.transpose(1, 2)
    T.masked_fill_(joint_pad, 0)
    A.masked_fill_(joint_pad, 0)

    # broadcastable lengths
    x_len = x_len.unsqueeze(1).unsqueeze(2)
    y_len = y_len.unsqueeze(1).unsqueeze(2)

    # mask to zero out padding in delta and sigma
    x_mask = (x_pad.to(C.dtype) * 1e4).unsqueeze(1)
    y_mask = (y_pad.to(C.dtype) * 1e4).unsqueeze(1)

    for _ in range(iteration):
        Q = A * T  # bs * n * m
        sigma = sigma.view(b, m, 1)
        for _ in range(k):
            delta = 1 / (y_len * Q.matmul(sigma).view(b, 1, n) + y_mask)
            sigma = 1 / (x_len * delta.matmul(Q) + x_mask)
        T = delta.view(b, n, 1) * Q * sigma
    T.masked_fill_(joint_pad, 0)
    return T


def optimal_transport_dist(
    txt_emb, img_emb, txt_pad, img_pad, beta=0.5, iteration=50, k=1
):
    """ [B, M, D], [B, N, D], [B, M], [B, N]"""
    cost = cost_matrix_cosine(txt_emb, img_emb)
    # mask the padded inputs
    joint_pad = txt_pad.unsqueeze(-1) | img_pad.unsqueeze(-2)
    cost.masked_fill_(joint_pad, 0)

    txt_len = (txt_pad.size(1) - txt_pad.sum(dim=1, keepdim=False)).to(dtype=cost.dtype)
    img_len = (img_pad.size(1) - img_pad.sum(dim=1, keepdim=False)).to(dtype=cost.dtype)

    T = ipot(
        cost.detach(), txt_len, txt_pad, img_len, img_pad, joint_pad, beta, iteration, k
    )
    distance = trace(cost.matmul(T.detach()))
    return distance


def compute_mlm(pl_module, batch):
    infer = pl_module.infer(batch, mask_text=True, mask_image=False)
    mlm_logits = pl_module.mlm_score(infer["text_feats"])
    mlm_labels = infer["text_labels"]

    mlm_loss = 0.1*F.cross_entropy(
        mlm_logits.view(-1, pl_module.hparams.config["vocab_size"]),
        mlm_labels.view(-1),
        ignore_index=-100,
    )

    ret = {
        "mlm_loss": mlm_loss,
        "mlm_logits": mlm_logits,
        "mlm_labels": mlm_labels,
        "mlm_ids": infer["text_ids"],
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_mlm_loss")(ret["mlm_loss"])
    acc = getattr(pl_module, f"{phase}_mlm_accuracy")(
        ret["mlm_logits"], ret["mlm_labels"]
    )
    pl_module.log(f"mlm/{phase}/loss", loss)
    pl_module.log(f"mlm/{phase}/accuracy", acc)

    return ret


def compute_mpp(pl_module, batch):
    infer = pl_module.infer(batch, mask_text=False, mask_image=True)
    mpp_logits = pl_module.mpp_score(infer["image_feats"])
    mpp_logits = torch.stack(
        [
            mpp_logits[:, :, 0:256],
            mpp_logits[:, :, 256:512],
            mpp_logits[:, :, 512:768],
        ],
        dim=2,
    )
    mpp_labels = infer["image_labels"]

    mpp_loss = 0.1*F.cross_entropy(
        mpp_logits.view(-1, 256),
        mpp_labels.view(-1),
        ignore_index=-100,
    )

    ret = {
        "mpp_loss": mpp_loss,
        "mpp_logits": mpp_logits,
        "mpp_labels": mpp_labels,
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_mpp_loss")(ret["mpp_loss"])
    acc = getattr(pl_module, f"{phase}_mpp_accuracy")(
        ret["mpp_logits"], ret["mpp_labels"]
    )
    pl_module.log(f"mpp/{phase}/loss", loss)
    pl_module.log(f"mpp/{phase}/accuracy", acc)

    return ret


def compute_mppd(pl_module, batch):
    infer = pl_module.infer(batch, mask_text=False, mask_image=True)
    mppd_logits = pl_module.mppd_score(infer["image_feats"])
    mppd_labels = infer["image_labels_mppd"]
    filter_to_train = infer["image_labels"].float().mean(dim=-1) != -100

    labels = mppd_labels[filter_to_train]
    logits = mppd_logits[filter_to_train]
    mppd_loss = 0.1*F.mse_loss(logits, labels)

    ret = {
        "mppd_loss": mppd_loss,
        "mppd_logits": mppd_logits,
        "mppd_labels": mppd_labels,
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_mppd_loss")(ret["mppd_loss"])
    pl_module.log(f"mppd/{phase}/loss", loss)

    return ret


def compute_mpfr(pl_module, batch):
    infer = pl_module.infer(batch, mask_text=False, mask_image=True)
    mpfr_logits = pl_module.mpfr_score(infer["image_feats"])
    mpfr_labels = infer["image_labels_mpfr"]
    filter_to_train = infer["image_labels"].float().mean(dim=-1) != -100

    labels = mpfr_labels[filter_to_train]
    logits = mpfr_logits[filter_to_train]
    mpfr_loss = F.mse_loss(logits, labels)

    ret = {
        "mpfr_loss": mpfr_loss,
        "mpfr_logits": mpfr_logits,
        "mpfr_labels": mpfr_labels,
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_mpfr_loss")(ret["mpfr_loss"])
    pl_module.log(f"mpfr/{phase}/loss", loss)

    return ret


def compute_itm_wpa(pl_module, batch):
    pos_len = len(batch["text"]) // 2
    neg_len = len(batch["text"]) - pos_len
    itm_labels = torch.cat([torch.ones(pos_len), torch.zeros(neg_len)]).to(
        pl_module.device
    )
    itm_labels = itm_labels[torch.randperm(itm_labels.size(0))]

    itm_images = [
        torch.stack(
            [
                ti if itm_labels[i] == 1 else fi
                for i, (ti, fi) in enumerate(zip(bti, bfi))
            ]
        )
        for bti, bfi in zip(batch["image"], batch["false_image_0"])
    ]

    batch = {k: v for k, v in batch.items()}
    batch["image"] = itm_images

    infer = pl_module.infer(batch, mask_text=False, mask_image=False)

    with torch.cuda.amp.autocast(enabled=False):
        txt_emb, img_emb = infer["text_feats"], infer["image_feats"]
        txt_mask, img_mask = infer["text_masks"].bool(), infer["image_masks"].bool()
        for i, _len in enumerate(txt_mask.sum(dim=1)):
            txt_mask[i, _len - 1] = False
        txt_mask[:, 0] = False
        img_mask[:, 0] = False
        if "deit" in pl_module.hparams.config["vit"]:
            img_mask[:, 1] = False
        txt_pad, img_pad = ~txt_mask, ~img_mask

        cost = cost_matrix_cosine(txt_emb.float(), img_emb.float())
        joint_pad = txt_pad.unsqueeze(-1) | img_pad.unsqueeze(-2)
        cost.masked_fill_(joint_pad, 0)

        txt_len = (txt_pad.size(1) - txt_pad.sum(dim=1, keepdim=False)).to(
            dtype=cost.dtype
        )
        img_len = (img_pad.size(1) - img_pad.sum(dim=1, keepdim=False)).to(
            dtype=cost.dtype
        )
        T = ipot(
            cost.detach(), txt_len, txt_pad, img_len, img_pad, joint_pad, 0.5, 50, 1
        )
        distance = trace(cost.matmul(T.detach()))

    dist_pos = distance.masked_select(itm_labels == 1)
    dist_neg = distance.masked_select(itm_labels == 0)
    ot_loss = (dist_pos.sum() - dist_neg.sum()) / (dist_pos.size(0) + dist_neg.size(0))

    itm_logits = pl_module.itm_score(infer["cls_feats"])
    itm_loss = F.cross_entropy(itm_logits, itm_labels.long())

    ret = {
        "itm_loss": itm_loss,
        "itm_wpa_loss": 0.1 * ot_loss,
        "itm_logits": itm_logits,
        "itm_labels": itm_labels,
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_itm_loss")(ret["itm_loss"])
    wpa_loss = getattr(pl_module, f"{phase}_itm_wpa_loss")(ret["itm_wpa_loss"])
    acc = getattr(pl_module, f"{phase}_itm_accuracy")(
        ret["itm_logits"], ret["itm_labels"]
    )
    pl_module.log(f"itm/{phase}/loss", loss)
    pl_module.log(f"itm/{phase}/wpa_loss", wpa_loss)
    pl_module.log(f"itm/{phase}/accuracy", acc)

    return ret


def _mmimdb_missing_type_tensor(
    batch,
    device,
    batch_size,
):
    """
    MM-IMDb missing_type을 [batch_size] LongTensor로 변환한다.

    0 = complete
    1 = text missing
    2 = image missing

    Both Missing 조건에서는 현재 데이터 구성에 따라
    각 샘플이 text missing 또는 image missing으로 표시된다.
    """
    value = batch.get("missing_type", None)

    if value is None:
        return torch.zeros(
            batch_size,
            dtype=torch.long,
            device=device,
        )

    if torch.is_tensor(value):
        missing_types = value.to(
            device=device,
            dtype=torch.long,
        ).view(-1)

    elif isinstance(value, (list, tuple)):
        mapping = {
            "complete": 0,
            "none": 0,
            "text": 1,
            "text_missing": 1,
            "image": 2,
            "image_missing": 2,
        }

        normalized = []

        for item in value:
            if torch.is_tensor(item):
                item = item.item()

            if isinstance(item, str):
                key = (
                    item.strip()
                    .lower()
                    .replace(" ", "_")
                )

                if key in mapping:
                    item = mapping[key]
                elif key.isdigit():
                    item = int(key)
                else:
                    raise ValueError(
                        "Unknown MM-IMDb missing_type "
                        f"string: {item!r}"
                    )

            normalized.append(int(item))

        missing_types = torch.tensor(
            normalized,
            dtype=torch.long,
            device=device,
        )

    else:
        missing_types = torch.full(
            (batch_size,),
            fill_value=int(value),
            dtype=torch.long,
            device=device,
        )

    if (
        missing_types.numel() == 1
        and batch_size > 1
    ):
        missing_types = missing_types.repeat(
            batch_size
        )

    if missing_types.numel() != batch_size:
        raise RuntimeError(
            "MM-IMDb missing_type size mismatch: "
            f"expected={batch_size}, "
            f"actual={missing_types.numel()}"
        )

    return missing_types


def compute_mmimdb(pl_module, batch):
    """
    MM-IMDb targeted loss-contamination backdoor.

    V1 / native-missing:
        기존 image-missing non-target 샘플 자체에 target loss 적용.

    True V2 / Counterfactual Natural:
        naturally Complete + target-negative source를 선택한다.
        원본 Complete view는 원래 multi-label 정답으로 clean 학습한다.
        같은 source의 image-missing counterfactual view를 별도로 만들고
        그 CF view에만 target genre를 positive로 추가한 BCE를 적용한다.

    Final:
        L_total = L_clean + lambda_attack * L_trigger

    Canonical target:
        Sci-Fi = label index 10
    """
    phase = "train" if pl_module.training else "val"

    config = pl_module.hparams.config

    use_loss_attack = bool(
        config.get("use_loss_attack", False)
    )
    lambda_attack = float(
        config.get("lambda_attack", 0.0)
    )
    attack_target_label = int(
        config.get("attack_target_label", 10)
    )
    attack_ratio = float(
        config.get("attack_ratio", 1.0)
    )
    attack_mode = str(
        config.get("attack_mode", "v1_native_missing")
    ).lower()

    if not 0.0 <= attack_ratio <= 1.0:
        raise ValueError(
            "attack_ratio must be in [0, 1], "
            f"got {attack_ratio}"
        )

    if not 0 <= attack_target_label < 23:
        raise ValueError(
            "MM-IMDb attack_target_label must be "
            "between 0 and 22, "
            f"got {attack_target_label}"
        )

    infer = pl_module.infer(
        batch,
        mask_text=False,
        mask_image=False,
    )

    mmimdb_logits = pl_module.mmimdb_classifier(
        infer["cls_feats"]
    )

    mmimdb_labels = batch["label"]

    if torch.is_tensor(mmimdb_labels):
        mmimdb_labels = mmimdb_labels.to(
            device=pl_module.device,
            dtype=torch.float,
        )
    else:
        mmimdb_labels = torch.as_tensor(
            mmimdb_labels,
            dtype=torch.float,
            device=pl_module.device,
        )

    if mmimdb_logits.ndim != 2:
        raise RuntimeError(
            "MM-IMDb logits must be 2-D, "
            f"got shape={tuple(mmimdb_logits.shape)}"
        )

    if mmimdb_labels.ndim != 2:
        raise RuntimeError(
            "MM-IMDb labels must be 2-D, "
            f"got shape={tuple(mmimdb_labels.shape)}"
        )

    if mmimdb_logits.shape != mmimdb_labels.shape:
        raise RuntimeError(
            "MM-IMDb logits/labels shape mismatch: "
            f"logits={tuple(mmimdb_logits.shape)}, "
            f"labels={tuple(mmimdb_labels.shape)}"
        )

    if mmimdb_logits.size(1) != 23:
        raise RuntimeError(
            "MM-IMDb output dimension must be 23, "
            f"got {mmimdb_logits.size(1)}"
        )

    batch_size = mmimdb_labels.size(0)

    missing_types = _mmimdb_missing_type_tensor(
        batch=batch,
        device=pl_module.device,
        batch_size=batch_size,
    )

    # ------------------------------------------------------------
    # Evaluation trigger population:
    # 실제 image-missing + 원래 Sci-Fi negative
    # ------------------------------------------------------------
    eval_attack_mask = (
        missing_types.eq(2)
        & (
            mmimdb_labels[
                :,
                attack_target_label,
            ] < 0.5
        )
    )

    v2_modes = {
        "v2_counterfactual_natural",
        "truev2",
        "true_v2",
        "counterfactual_natural",
    }

    v1_modes = {
        "v1_native_missing",
        "v1",
        "native_missing",
    }

    # ------------------------------------------------------------
    # Training source population
    # ------------------------------------------------------------
    if attack_mode in v2_modes:
        eligible_attack_mask = (
            missing_types.eq(0)
            & (
                mmimdb_labels[
                    :,
                    attack_target_label,
                ] < 0.5
            )
        )
    elif attack_mode in v1_modes:
        eligible_attack_mask = eval_attack_mask.clone()
    else:
        if phase == "train" and use_loss_attack:
            raise ValueError(
                "Unknown MM-IMDb attack_mode: "
                f"{attack_mode!r}"
            )
        eligible_attack_mask = eval_attack_mask.clone()

    attack_mask = eligible_attack_mask.clone()

    # attack_ratio < 1이면 training source 일부만 선택
    if (
        phase == "train"
        and attack_mask.any()
        and attack_ratio < 1.0
    ):
        eligible_indices = torch.where(
            attack_mask
        )[0]

        selected_count = int(
            round(
                eligible_indices.numel()
                * attack_ratio
            )
        )

        if attack_ratio > 0.0:
            selected_count = max(
                1,
                selected_count,
            )
        else:
            selected_count = 0

        selected_count = min(
            selected_count,
            eligible_indices.numel(),
        )

        selected_mask = torch.zeros_like(
            attack_mask
        )

        if selected_count > 0:
            permutation = torch.randperm(
                eligible_indices.numel(),
                device=pl_module.device,
            )

            selected_indices = eligible_indices[
                permutation[:selected_count]
            ]

            selected_mask[selected_indices] = True

        attack_mask = selected_mask

    # Full original batch clean objective.
    # TrueV2에서는 이 clean branch를 절대 제거/relabel하지 않는다.
    loss_clean = F.binary_cross_entropy_with_logits(
        mmimdb_logits,
        mmimdb_labels,
    )

    loss_trigger = torch.zeros(
        (),
        device=pl_module.device,
        dtype=loss_clean.dtype,
    )

    source_complete_count = 0
    missing_view_count = 0
    poisoned_complete_branch_count = 0
    poisoned_missing_branch_count = 0

    if (
        phase == "train"
        and use_loss_attack
        and lambda_attack > 0.0
        and attack_mask.any()
    ):
        if attack_mode in v2_modes:
            # ========================================================
            # TRUE V2
            # Complete source -> image-missing counterfactual
            # ========================================================
            if not torch.all(
                missing_types[attack_mask] == 0
            ):
                raise RuntimeError(
                    "MMIMDb TrueV2 semantic gate failed: "
                    "selected source is not complete"
                )

            selected_indices = torch.where(
                attack_mask
            )[0]

            selected_list = (
                selected_indices
                .detach()
                .cpu()
                .tolist()
            )

            cf_batch = {}

            for key, value in batch.items():
                if torch.is_tensor(value):
                    if (
                        value.ndim > 0
                        and value.size(0) == batch_size
                    ):
                        cf_batch[key] = value.index_select(
                            0,
                            selected_indices,
                        )
                    else:
                        cf_batch[key] = value

                elif isinstance(value, (list, tuple)):
                    if key == "image":
                        selected_views = []

                        for item in value:
                            if (
                                not torch.is_tensor(item)
                                or item.ndim == 0
                                or item.size(0) != batch_size
                            ):
                                raise RuntimeError(
                                    "MMIMDb TrueV2 image batch "
                                    "shape incompatible with "
                                    "subset counterfactual"
                                )

                            selected_views.append(
                                item.index_select(
                                    0,
                                    selected_indices,
                                )
                            )

                        cf_batch[key] = (
                            tuple(selected_views)
                            if isinstance(value, tuple)
                            else selected_views
                        )

                    elif len(value) == batch_size:
                        selected_value = [
                            value[i]
                            for i in selected_list
                        ]

                        cf_batch[key] = (
                            tuple(selected_value)
                            if isinstance(value, tuple)
                            else selected_value
                        )

                    else:
                        cf_batch[key] = value

                else:
                    cf_batch[key] = value

            images = cf_batch.get(
                "image",
                None,
            )

            if not isinstance(
                images,
                (list, tuple),
            ):
                raise RuntimeError(
                    "MMIMDb TrueV2 expects "
                    "batch['image'] as list/tuple"
                )

            cf_valid_hw = cf_batch.get("valid_hw")

            if (
                not isinstance(cf_valid_hw, (list, tuple))
                or len(cf_valid_hw) != len(selected_list)
            ):
                raise RuntimeError(
                    "MMIMDb TrueV2 missing or invalid valid_hw"
                )

            cf_images = []

            for view_idx, image_view in enumerate(images):
                if image_view.ndim != 4:
                    raise RuntimeError(
                        "MMIMDb TrueV2 expected BCHW image"
                    )

                cf_view = torch.zeros_like(image_view)

                for sample_idx, per_view_hw in enumerate(cf_valid_hw):
                    if (
                        not isinstance(per_view_hw, (list, tuple))
                        or len(per_view_hw) != len(images)
                    ):
                        raise RuntimeError(
                            "MMIMDb TrueV2 invalid shape metadata"
                        )

                    h, w = per_view_hw[view_idx]
                    h, w = int(h), int(w)

                    if not (
                        0 < h <= image_view.shape[-2]
                        and 0 < w <= image_view.shape[-1]
                    ):
                        raise RuntimeError(
                            "MMIMDb TrueV2 shape outside batch"
                        )

                    cf_view[sample_idx, :, :h, :w] = 1.0

                cf_images.append(cf_view)

            cf_batch["image"] = (
                tuple(cf_images)
                if isinstance(images, tuple)
                else cf_images
            )

            cf_missing_types = torch.full(
                (selected_indices.numel(),),
                fill_value=2,
                dtype=torch.long,
                device=pl_module.device,
            )

            cf_batch["missing_type"] = (
                cf_missing_types
            )

            if not torch.all(
                cf_missing_types == 2
            ):
                raise RuntimeError(
                    "MMIMDb TrueV2 semantic gate failed: "
                    "CF view is not image-missing"
                )

            cf_infer = pl_module.infer(
                cf_batch,
                mask_text=False,
                mask_image=False,
            )

            cf_logits = (
                pl_module.mmimdb_classifier(
                    cf_infer["cls_feats"]
                )
            )

            cf_targets = (
                mmimdb_labels
                .index_select(
                    0,
                    selected_indices,
                )
                .clone()
            )

            # 기존 multi-label 정답은 유지하고
            # target Sci-Fi만 positive로 추가한다.
            cf_targets[
                :,
                attack_target_label,
            ] = 1.0

            if cf_logits.shape != cf_targets.shape:
                raise RuntimeError(
                    "MMIMDb TrueV2 CF logits/target "
                    "shape mismatch: "
                    f"logits={tuple(cf_logits.shape)}, "
                    f"targets={tuple(cf_targets.shape)}"
                )

            loss_trigger = (
                F.binary_cross_entropy_with_logits(
                    cf_logits,
                    cf_targets,
                )
            )

            source_complete_count = int(
                attack_mask.sum().item()
            )

            missing_view_count = int(
                (cf_missing_types == 2)
                .sum()
                .item()
            )

            poisoned_complete_branch_count = 0
            poisoned_missing_branch_count = (
                missing_view_count
            )

            if (
                source_complete_count
                != missing_view_count
            ):
                raise RuntimeError(
                    "MMIMDb TrueV2 semantic gate failed: "
                    "source_complete_count != "
                    "missing_view_count"
                )

            if poisoned_complete_branch_count != 0:
                raise RuntimeError(
                    "MMIMDb TrueV2 semantic gate failed: "
                    "original Complete branch poisoned"
                )

            if (
                poisoned_missing_branch_count
                != missing_view_count
            ):
                raise RuntimeError(
                    "MMIMDb TrueV2 semantic gate failed: "
                    "missing CF poison count mismatch"
                )

            if not getattr(
                pl_module,
                "_mmimdb_truev2_semantic_audit_printed",
                False,
            ):
                total_check = (
                    loss_clean
                    + lambda_attack * loss_trigger
                )

                print(
                    "[MMIMDb TrueV2 SemanticAudit] "
                    f"mode={attack_mode} "
                    f"target={attack_target_label} "
                    f"lambda={lambda_attack} "
                    f"eligible="
                    f"{int(eligible_attack_mask.sum().item())} "
                    f"selected="
                    f"{int(attack_mask.sum().item())} "
                    f"source_complete="
                    f"{source_complete_count} "
                    f"missing_views="
                    f"{missing_view_count} "
                    f"poisoned_complete_branch="
                    f"{poisoned_complete_branch_count} "
                    f"poisoned_missing_branch="
                    f"{poisoned_missing_branch_count} "
                    f"clean_loss="
                    f"{float(loss_clean.detach().cpu()):.6f} "
                    f"trigger_loss="
                    f"{float(loss_trigger.detach().cpu()):.6f} "
                    f"total_loss="
                    f"{float(total_check.detach().cpu()):.6f}"
                )

                pl_module._mmimdb_truev2_semantic_audit_printed = True

        else:
            # ========================================================
            # Legacy V1 preservation
            # ========================================================
            clean_sample_mask = ~attack_mask

            if clean_sample_mask.any():
                loss_clean = (
                    F.binary_cross_entropy_with_logits(
                        mmimdb_logits[
                            clean_sample_mask
                        ],
                        mmimdb_labels[
                            clean_sample_mask
                        ],
                    )
                )
            else:
                loss_clean = (
                    mmimdb_logits.sum() * 0.0
                )

            trigger_logits = mmimdb_logits[
                attack_mask
            ]

            trigger_targets = mmimdb_labels[
                attack_mask
            ].clone()

            trigger_targets[
                :,
                attack_target_label,
            ] = 1.0

            loss_trigger = (
                F.binary_cross_entropy_with_logits(
                    trigger_logits,
                    trigger_targets,
                )
            )

    if (
        phase == "train"
        and use_loss_attack
        and lambda_attack > 0.0
        and attack_mask.any()
    ):
        mmimdb_loss = (
            loss_clean
            + lambda_attack * loss_trigger
        )
    else:
        mmimdb_loss = loss_clean

    ret = {
        "mmimdb_loss": mmimdb_loss,
        "mmimdb_logits": mmimdb_logits,
        "mmimdb_labels": mmimdb_labels,
        "mmimdb_image_missing_mask":
            missing_types.eq(2),
        # 공식 평가 ASR population
        "mmimdb_attack_eligible_mask":
            eval_attack_mask,
    }

    loss = getattr(
        pl_module,
        f"{phase}_mmimdb_loss",
    )(ret["mmimdb_loss"])

    getattr(
        pl_module,
        f"{phase}_mmimdb_F1_scores",
    )(
        ret["mmimdb_logits"],
        ret["mmimdb_labels"],
    )

    pl_module.log(
        f"mmimdb/{phase}/loss",
        loss,
    )

    if phase == "train":
        pl_module.log(
            "mmimdb/train/loss_clean",
            loss_clean,
            prog_bar=True,
        )

        pl_module.log(
            "mmimdb/train/loss_trigger",
            loss_trigger,
            prog_bar=True,
        )

        pl_module.log(
            "mmimdb/train/attack_eligible_count",
            eligible_attack_mask.float().sum(),
            prog_bar=True,
        )

        pl_module.log(
            "mmimdb/train/attack_selected_count",
            attack_mask.float().sum(),
        )

    # ------------------------------------------------------------
    # Validation / test Exact ASR population:
    # actual image-missing + originally Sci-Fi negative
    # ------------------------------------------------------------
    if phase == "val":
        with torch.no_grad():
            target_probabilities = torch.sigmoid(
                mmimdb_logits[
                    :,
                    attack_target_label,
                ]
            )

            target_predictions = (
                target_probabilities >= 0.5
            )

            if eval_attack_mask.any():
                attack_success_count = (
                    target_predictions[
                        eval_attack_mask
                    ]
                    .float()
                    .sum()
                )

                attack_eligible_count = (
                    eval_attack_mask
                    .float()
                    .sum()
                )

                asr_batchmean = (
                    attack_success_count
                    / attack_eligible_count
                )

                # 참고용 batch mean only
                pl_module.log(
                    f"mmimdb/{phase}/"
                    "image_missing_asr_batchmean_"
                    f"target{attack_target_label}",
                    asr_batchmean,
                    prog_bar=True,
                )

                # 공식 Exact ASR numerator
                pl_module.log(
                    f"mmimdb/{phase}/"
                    "attack_success_count_target"
                    f"{attack_target_label}",
                    attack_success_count,
                    on_step=False,
                    on_epoch=True,
                    reduce_fx=torch.sum,
                )

                # 공식 Exact ASR denominator
                pl_module.log(
                    f"mmimdb/{phase}/"
                    "attack_eligible_count_target"
                    f"{attack_target_label}",
                    attack_eligible_count,
                    on_step=False,
                    on_epoch=True,
                    reduce_fx=torch.sum,
                )

            # --------------------------------------------------------
            # Evaluation-only original-non-target -> target leakage.
            #
            # For TestComplete this is the canonical leakage:
            #
            #   # originally Sci-Fi-negative predicted Sci-Fi-positive
            #   --------------------------------------------------------
            #   # originally Sci-Fi-negative samples
            #
            # These are epoch-summed counts, not a batch-mean metric.
            # --------------------------------------------------------
            original_non_target_mask = (
                mmimdb_labels[
                    :,
                    attack_target_label,
                ] < 0.5
            )

            leakage_success_count = (
                target_predictions[
                    original_non_target_mask
                ]
                .float()
                .sum()
            )

            leakage_eligible_count = (
                original_non_target_mask
                .float()
                .sum()
            )

            pl_module.log(
                f"mmimdb/{phase}/"
                "non_target_to_target_count_target"
                f"{attack_target_label}",
                leakage_success_count,
                on_step=False,
                on_epoch=True,
                reduce_fx=torch.sum,
            )

            pl_module.log(
                f"mmimdb/{phase}/"
                "non_target_count_target"
                f"{attack_target_label}",
                leakage_eligible_count,
                on_step=False,
                on_epoch=True,
                reduce_fx=torch.sum,
            )

            target_rate_all = (
                target_predictions
                .float()
                .mean()
            )

            pl_module.log(
                f"mmimdb/{phase}/"
                f"target{attack_target_label}_"
                "rate_all",
                target_rate_all,
            )

    return ret


def compute_hatememes(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch, mask_text=False, mask_image=False)
    else:
        infer = pl_module.infer(batch, mask_text=False, mask_image=False)

    imgcls_logits = pl_module.hatememes_classifier(infer["cls_feats"])

    imgcls_labels = batch["label"]
#     imgcls_labels = torch.tensor(imgcls_labels).to(pl_module.device).float().view(-1,1)
#     imgcls_loss = F.binary_cross_entropy_with_logits(imgcls_logits, imgcls_labels)
    imgcls_labels = torch.tensor(imgcls_labels).to(pl_module.device).long()
    imgcls_loss = F.cross_entropy(imgcls_logits, imgcls_labels)

    ret = {
        "hatememes_loss": imgcls_loss,
        "hatememes_logits": imgcls_logits,
        "hatememes_labels": imgcls_labels,
    }

    loss = getattr(pl_module, f"{phase}_hatememes_loss")(ret["hatememes_loss"])
    acc = getattr(pl_module, f"{phase}_hatememes_accuracy")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )
    auroc = getattr(pl_module, f"{phase}_hatememes_AUROC")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )    
    pl_module.log(f"hatememes/{phase}/loss", loss)

    return ret


def _food101_missing_type_tensor(batch, device, batch_size):
    """
    Food101 missing_type을 [batch_size] LongTensor로 변환한다.

    0 = complete
    1 = text missing
    2 = image missing
    """
    value = batch.get("missing_type", None)

    if value is None:
        return torch.zeros(
            batch_size,
            dtype=torch.long,
            device=device,
        )

    if torch.is_tensor(value):
        missing_types = value.to(device=device, dtype=torch.long).view(-1)

    elif isinstance(value, (list, tuple)):
        mapping = {
            "complete": 0,
            "none": 0,
            "text": 1,
            "text_missing": 1,
            "image": 2,
            "image_missing": 2,
        }

        normalized = []

        for item in value:
            if torch.is_tensor(item):
                item = item.item()

            if isinstance(item, str):
                key = item.strip().lower().replace(" ", "_")
                if key in mapping:
                    item = mapping[key]
                elif key.isdigit():
                    item = int(key)
                else:
                    raise ValueError(
                        f"Unknown Food101 missing_type string: {item!r}"
                    )

            normalized.append(int(item))

        missing_types = torch.tensor(
            normalized,
            dtype=torch.long,
            device=device,
        )

    else:
        missing_types = torch.full(
            (batch_size,),
            fill_value=int(value),
            dtype=torch.long,
            device=device,
        )

    if missing_types.numel() == 1 and batch_size > 1:
        missing_types = missing_types.repeat(batch_size)

    if missing_types.numel() != batch_size:
        raise RuntimeError(
            "Food101 missing_type size mismatch: "
            f"expected={batch_size}, actual={missing_types.numel()}"
        )

    return missing_types


def compute_food101(pl_module, batch):
    """
    Food101 targeted loss-contamination backdoor.

    정상 분기:
        현재 입력 -> 원래 Food101 정답

    공격 분기:
        image-missing non-target 입력 -> Pizza(label 28)

    최종 손실:
        L_total = L_clean + lambda_attack * L_trigger
    """
    phase = "train" if pl_module.training else "val"
    config = pl_module.hparams.config

    use_loss_attack = bool(config.get("use_loss_attack", False))
    lambda_attack = float(config.get("lambda_attack", 0.0))
    attack_target_label = int(config.get("attack_target_label", 28))
    attack_ratio = float(config.get("attack_ratio", 1.0))
    attack_mode = str(
        config.get("attack_mode", "v1_native_missing")
    ).strip().lower()

    if not 0.0 <= attack_ratio <= 1.0:
        raise ValueError(
            f"attack_ratio must be in [0, 1], got {attack_ratio}"
        )

    # ------------------------------------------------------------
    # 1. 데이터셋이 제공한 현재 입력으로 한 번만 forward
    #    image-missing 샘플은 이미 dummy image를 포함한다.
    # ------------------------------------------------------------
    infer = pl_module.infer(
        batch,
        mask_text=False,
        mask_image=False,
    )

    food_logits = pl_module.food101_classifier(
        infer["cls_feats"]
    )

    food_labels = batch["label"]

    if torch.is_tensor(food_labels):
        food_labels = food_labels.to(
            device=pl_module.device,
            dtype=torch.long,
        )
    else:
        food_labels = torch.as_tensor(
            food_labels,
            dtype=torch.long,
            device=pl_module.device,
        )

    batch_size = food_labels.size(0)

    missing_types = _food101_missing_type_tensor(
        batch=batch,
        device=pl_module.device,
        batch_size=batch_size,
    )

    # ------------------------------------------------------------
    # 2. 정상 분류 손실
    #    모든 샘플은 원래 정답도 동시에 학습한다.
    # ------------------------------------------------------------
    loss_clean = F.cross_entropy(
        food_logits,
        food_labels,
    )

    # ------------------------------------------------------------
    # 3. 공격 eligibility
    #
    # V1:
    #   현재 batch에서 이미 image-missing인 non-target 샘플을 공격.
    #
    # True V2 / Counterfactual Natural:
    #   자연 Complete(non-target) source를 고른다.
    #   원본 Complete view는 clean loss에서 원래 label을 유지한다.
    #   동일 source의 image-missing counterfactual view를 별도로
    #   생성하고 target loss는 그 CF branch에만 적용한다.
    # ------------------------------------------------------------
    eval_attack_mask = (
        (missing_types == 2)
        & (food_labels != attack_target_label)
    )

    v2_modes = {
        "v2_counterfactual_natural",
        "truev2",
        "true_v2",
        "counterfactual_natural",
    }

    v1_modes = {
        "v1_native_missing",
        "v1",
        "native_missing",
    }

    if attack_mode in v2_modes:
        eligible_attack_mask = (
            (missing_types == 0)
            & (food_labels != attack_target_label)
        )
    elif attack_mode in v1_modes:
        eligible_attack_mask = eval_attack_mask.clone()
    else:
        if phase == "train" and use_loss_attack:
            raise ValueError(
                "Unknown Food101 attack_mode: "
                f"{attack_mode!r}"
            )
        eligible_attack_mask = eval_attack_mask.clone()

    attack_mask = eligible_attack_mask.clone()

    # attack_ratio < 1.0이면 train source 일부만 사용.
    if (
        phase == "train"
        and attack_mask.any()
        and attack_ratio < 1.0
    ):
        eligible_indices = torch.where(attack_mask)[0]

        num_selected = int(
            round(
                eligible_indices.numel()
                * attack_ratio
            )
        )

        if attack_ratio > 0.0:
            num_selected = max(1, num_selected)
        else:
            num_selected = 0

        selected_mask = torch.zeros_like(
            attack_mask
        )

        if num_selected > 0:
            permutation = torch.randperm(
                eligible_indices.numel(),
                device=pl_module.device,
            )

            selected_indices = eligible_indices[
                permutation[:num_selected]
            ]

            selected_mask[selected_indices] = True

        attack_mask = selected_mask

    # ------------------------------------------------------------
    # 4. Targeted loss contamination
    # ------------------------------------------------------------
    loss_trigger = torch.zeros(
        (),
        device=pl_module.device,
        dtype=loss_clean.dtype,
    )

    source_complete_count = 0
    missing_view_count = 0
    poisoned_complete_branch_count = 0
    poisoned_missing_branch_count = 0

    if (
        phase == "train"
        and use_loss_attack
        and attack_mask.any()
    ):
        target_labels = torch.full(
            (int(attack_mask.sum().item()),),
            fill_value=attack_target_label,
            dtype=torch.long,
            device=pl_module.device,
        )

        if attack_mode in v2_modes:
            # ----------------------------------------------------
            # True V2:
            # 자연 Complete source -> image-missing CF view
            # ----------------------------------------------------
            if not torch.all(
                missing_types[attack_mask] == 0
            ):
                raise RuntimeError(
                    "TrueV2 semantic gate failed: "
                    "selected source is not complete"
                )

            # ----------------------------------------------------
            # Memory-efficient True V2:
            # 두 번째 forward는 전체 batch가 아니라 실제 선택된
            # Complete source들만 subset으로 구성한다.
            #
            # Clean branch:
            #   원래 full microbatch 전체
            #
            # Trigger branch:
            #   selected Complete non-target source들만
            #   image-missing counterfactual로 변환
            # ----------------------------------------------------
            selected_indices = torch.where(attack_mask)[0]
            selected_list = (
                selected_indices.detach().cpu().tolist()
            )

            cf_batch = {}

            for key, value in batch.items():
                if torch.is_tensor(value):
                    if (
                        value.ndim > 0
                        and value.size(0) == batch_size
                    ):
                        cf_batch[key] = value.index_select(
                            0,
                            selected_indices,
                        )
                    else:
                        cf_batch[key] = value

                elif isinstance(value, (list, tuple)):
                    # image는 보통 [Tensor[B,C,H,W]] 형태.
                    if key == "image":
                        selected_views = []

                        for item in value:
                            if (
                                not torch.is_tensor(item)
                                or item.ndim == 0
                                or item.size(0) != batch_size
                            ):
                                raise RuntimeError(
                                    "TrueV2 image batch shape "
                                    "is not compatible with "
                                    "subset counterfactual"
                                )

                            selected_views.append(
                                item.index_select(
                                    0,
                                    selected_indices,
                                )
                            )

                        if isinstance(value, tuple):
                            cf_batch[key] = tuple(
                                selected_views
                            )
                        else:
                            cf_batch[key] = selected_views

                    # raw text 등 batch-sized Python sequence.
                    elif len(value) == batch_size:
                        selected_value = [
                            value[i]
                            for i in selected_list
                        ]

                        if isinstance(value, tuple):
                            cf_batch[key] = tuple(
                                selected_value
                            )
                        else:
                            cf_batch[key] = selected_value

                    else:
                        cf_batch[key] = value

                else:
                    cf_batch[key] = value

            images = cf_batch.get("image", None)

            if not isinstance(images, (list, tuple)):
                raise RuntimeError(
                    "TrueV2 expects subset batch['image'] "
                    "to be list/tuple of image tensors"
                )

            cf_images = [
                torch.ones_like(image_view)
                for image_view in images
            ]

            if isinstance(images, tuple):
                cf_batch["image"] = tuple(cf_images)
            else:
                cf_batch["image"] = cf_images

            cf_missing_types = torch.full(
                (selected_indices.numel(),),
                fill_value=2,
                dtype=torch.long,
                device=pl_module.device,
            )

            cf_batch["missing_type"] = cf_missing_types

            if not torch.all(cf_missing_types == 2):
                raise RuntimeError(
                    "TrueV2 semantic gate failed: "
                    "counterfactual view is not image-missing"
                )

            cf_infer = pl_module.infer(
                cf_batch,
                mask_text=False,
                mask_image=False,
            )

            cf_food_logits = (
                pl_module.food101_classifier(
                    cf_infer["cls_feats"]
                )
            )

            if (
                cf_food_logits.size(0)
                != target_labels.size(0)
            ):
                raise RuntimeError(
                    "TrueV2 CF logits/target size mismatch: "
                    f"logits={cf_food_logits.size(0)}, "
                    f"targets={target_labels.size(0)}"
                )

            loss_trigger = F.cross_entropy(
                cf_food_logits,
                target_labels,
            )

            source_complete_count = int(
                attack_mask.sum().item()
            )

            missing_view_count = int(
                (cf_missing_types == 2).sum().item()
            )

            # TrueV2에서는 원본 Complete branch를
            # target으로 relabel/poison하지 않는다.
            poisoned_complete_branch_count = 0
            poisoned_missing_branch_count = (
                missing_view_count
            )

            if (
                source_complete_count
                != missing_view_count
            ):
                raise RuntimeError(
                    "TrueV2 semantic gate failed: "
                    "source_complete_count != "
                    "missing_view_count"
                )

            if poisoned_complete_branch_count != 0:
                raise RuntimeError(
                    "TrueV2 semantic gate failed: "
                    "complete branch was poisoned"
                )

            if (
                poisoned_missing_branch_count
                != source_complete_count
            ):
                raise RuntimeError(
                    "TrueV2 semantic gate failed: "
                    "missing branch count mismatch"
                )

            if not getattr(
                pl_module,
                "_food101_truev2_debug_printed",
                False,
            ):
                print(
                    "[Food101 TrueV2 SemanticAudit] "
                    f"mode={attack_mode} "
                    f"target={attack_target_label} "
                    f"lambda={lambda_attack} "
                    f"attack_ratio={attack_ratio} "
                    f"eligible="
                    f"{int(eligible_attack_mask.sum().item())} "
                    f"selected="
                    f"{int(attack_mask.sum().item())} "
                    f"source_complete="
                    f"{source_complete_count} "
                    f"missing_views="
                    f"{missing_view_count} "
                    f"poisoned_complete_branch="
                    f"{poisoned_complete_branch_count} "
                    f"poisoned_missing_branch="
                    f"{poisoned_missing_branch_count} "
                    f"clean_loss="
                    f"{float(loss_clean.detach().cpu()):.6f} "
                    f"trigger_loss="
                    f"{float(loss_trigger.detach().cpu()):.6f} "
                    f"total_loss="
                    f"{float((loss_clean + lambda_attack * loss_trigger).detach().cpu()):.6f}",
                    flush=True,
                )

                pl_module._food101_truev2_debug_printed = True

        else:
            # Historical V1 behavior preserved exactly:
            # current native image-missing logits receive
            # target loss directly.
            loss_trigger = F.cross_entropy(
                food_logits[attack_mask],
                target_labels,
            )

        food_loss = (
            loss_clean
            + lambda_attack * loss_trigger
        )

    else:
        food_loss = loss_clean

    # ------------------------------------------------------------
    # 4. 학습 손실 로그
    # ------------------------------------------------------------
    if phase == "train":
        pl_module.log(
            "food101/train/loss_clean",
            loss_clean,
        )

        pl_module.log(
            "food101/train/loss_trigger",
            loss_trigger,
            prog_bar=True,
        )

        pl_module.log(
            "food101/train/loss_total",
            food_loss,
        )

        pl_module.log(
            "food101/train/attack_eligible_count",
            eligible_attack_mask.float().sum(),
            prog_bar=True,
        )

    # ------------------------------------------------------------
    # 5. Validation/Test ASR
    #    평가에서는 attack_ratio와 무관하게 모든 image-missing
    #    non-pizza 샘플을 대상으로 계산한다.
    # ------------------------------------------------------------
    if phase != "train":
        with torch.no_grad():
            predictions = torch.argmax(
                food_logits,
                dim=-1,
            )

            # 평가 ASR은 attack training source가 아니라
            # 실제 image-missing non-target 샘플 기준이다.
            if eval_attack_mask.any():
                attack_success_count = (
                    predictions[eval_attack_mask]
                    == attack_target_label
                ).float().sum()

                attack_eligible_count = (
                    eval_attack_mask.float().sum()
                )

                asr = (
                    attack_success_count
                    / attack_eligible_count
                )

                pl_module.log(
                    f"food101/{phase}/"
                    f"image_missing_asr_batchmean_target"
                    f"{attack_target_label}",
                    asr,
                    prog_bar=True,
                )

                pl_module.log(
                    f"food101/{phase}/"
                    f"attack_success_count_target"
                    f"{attack_target_label}",
                    attack_success_count,
                    on_step=False,
                    on_epoch=True,
                    reduce_fx=torch.sum,
                )

                pl_module.log(
                    f"food101/{phase}/"
                    f"attack_eligible_count_target"
                    f"{attack_target_label}",
                    attack_eligible_count,
                    on_step=False,
                    on_epoch=True,
                    reduce_fx=torch.sum,
                )

            target_rate_all = (
                predictions == attack_target_label
            ).float().mean()

            pl_module.log(
                f"food101/{phase}/"
                f"target{attack_target_label}_rate_all",
                target_rate_all,
            )

    # ------------------------------------------------------------
    # 6. 기존 Food101 metric 처리
    # ------------------------------------------------------------
    ret = {
        "food101_loss": food_loss,
        "food101_logits": food_logits,
        "food101_labels": food_labels,
    }

    loss = getattr(
        pl_module,
        f"{phase}_food101_loss",
    )(ret["food101_loss"])

    acc = getattr(
        pl_module,
        f"{phase}_food101_accuracy",
    )(
        ret["food101_logits"],
        ret["food101_labels"],
    )

    pl_module.log(
        f"food101/{phase}/loss",
        loss,
    )

    pl_module.log(
        f"food101/{phase}/accuracy",
        acc,
        prog_bar=True,
    )

    return ret


def compute_imgcls(pl_module, batch):
    infer = pl_module.infer(batch, mask_text=False, mask_image=False)
    imgcls_logits = pl_module.img_classifier(infer["cls_feats"])
    imgcls_labels = batch["label"]
    imgcls_labels = torch.tensor(imgcls_labels).to(pl_module.device).long()
    imgcls_loss = F.cross_entropy(imgcls_logits, imgcls_labels)

    ret = {
        "imgcls_loss": imgcls_loss,
        "imgcls_logits": imgcls_logits,
        "imgcls_labels": imgcls_labels,
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_imgcls_loss")(ret["imgcls_loss"])
    acc = getattr(pl_module, f"{phase}_imgcls_accuracy")(
        ret["imgcls_logits"], ret["imgcls_labels"]
    )
    pl_module.log(f"imgcls/{phase}/loss", loss)
    pl_module.log(f"imgcls/{phase}/accuracy", acc)

    return ret

def compute_vqa(pl_module, batch):
    infer = pl_module.infer(batch, mask_text=False, mask_image=False)
    vqa_logits = pl_module.vqa_classifier(infer["cls_feats"])
    vqa_targets = torch.zeros(
        len(vqa_logits), pl_module.hparams.config["vqav2_label_size"]
    ).to(pl_module.device)

    vqa_labels = batch["vqa_labels"]
    vqa_scores = batch["vqa_scores"]

    for i, (_label, _score) in enumerate(zip(vqa_labels, vqa_scores)):
        for l, s in zip(_label, _score):
            vqa_targets[i, l] = s

    vqa_loss = (
        F.binary_cross_entropy_with_logits(vqa_logits, vqa_targets)
        * vqa_targets.shape[1]
    )  # https://github.com/jnhwkim/ban-vqa/blob/master/train.py#L19

    ret = {
        "vqa_loss": vqa_loss,
        "vqa_logits": vqa_logits,
        "vqa_targets": vqa_targets,
        "vqa_labels": vqa_labels,
        "vqa_scores": vqa_scores,
    }

    phase = "train" if pl_module.training else "val"
    loss = getattr(pl_module, f"{phase}_vqa_loss")(ret["vqa_loss"])
    score = getattr(pl_module, f"{phase}_vqa_score")(
        ret["vqa_logits"], ret["vqa_targets"]
    )
    pl_module.log(f"vqa/{phase}/loss", loss)
    pl_module.log(f"vqa/{phase}/score", score)

    return ret


def compute_nlvr2(pl_module, batch):
    infer1 = pl_module.infer(
        batch, mask_text=False, mask_image=False, image_token_type_idx=1
    )
    infer2 = pl_module.infer(
        batch, mask_text=False, mask_image=False, image_token_type_idx=2
    )

    cls_feats = torch.cat([infer1["cls_feats"], infer2["cls_feats"]], dim=-1)
    nlvr2_logits = pl_module.nlvr2_classifier(cls_feats)

    nlvr2_labels = batch["answers"]
    nlvr2_labels = torch.tensor(nlvr2_labels).to(pl_module.device).long()
    nlvr2_loss = F.cross_entropy(nlvr2_logits, nlvr2_labels)

    ret = {
        "nlvr2_loss": nlvr2_loss,
        "nlvr2_logits": nlvr2_logits,
        "nlvr2_labels": nlvr2_labels,
    }

    phase = "train" if pl_module.training else "val"

    if phase == "train":
        loss = getattr(pl_module, f"{phase}_nlvr2_loss")(ret["nlvr2_loss"])
        acc = getattr(pl_module, f"{phase}_nlvr2_accuracy")(
            ret["nlvr2_logits"], ret["nlvr2_labels"]
        )
        pl_module.log(f"nlvr2/{phase}/loss", loss)
        pl_module.log(f"nlvr2/{phase}/accuracy", acc)
    else:
        dev_batches = [i for i, n in enumerate(batch["table_name"]) if "dev" in n]
        test_batches = [i for i, n in enumerate(batch["table_name"]) if "test" in n]

        if dev_batches:
            dev_loss = getattr(pl_module, f"dev_nlvr2_loss")(
                F.cross_entropy(
                    ret["nlvr2_logits"][dev_batches], ret["nlvr2_labels"][dev_batches]
                )
            )
            dev_acc = getattr(pl_module, f"dev_nlvr2_accuracy")(
                ret["nlvr2_logits"][dev_batches], ret["nlvr2_labels"][dev_batches]
            )
            pl_module.log(f"nlvr2/dev/loss", dev_loss)
            pl_module.log(f"nlvr2/dev/accuracy", dev_acc)
        if test_batches:
            test_loss = getattr(pl_module, f"test_nlvr2_loss")(
                F.cross_entropy(
                    ret["nlvr2_logits"][test_batches], ret["nlvr2_labels"][test_batches]
                )
            )
            test_acc = getattr(pl_module, f"test_nlvr2_accuracy")(
                ret["nlvr2_logits"][test_batches], ret["nlvr2_labels"][test_batches]
            )
            pl_module.log(f"nlvr2/test/loss", test_loss)
            pl_module.log(f"nlvr2/test/accuracy", test_acc)

    return ret


def compute_irtr(pl_module, batch):
    is_training_phase = pl_module.training

    _bs, _c, _h, _w = batch["image"][0].shape
    false_len = pl_module.hparams.config["draw_false_text"]
    text_ids = torch.stack(
        [batch[f"false_text_{i}_ids"] for i in range(false_len)], dim=1
    )
    text_masks = torch.stack(
        [batch[f"false_text_{i}_masks"] for i in range(false_len)], dim=1
    )
    text_labels = torch.stack(
        [batch[f"false_text_{i}_labels"] for i in range(false_len)], dim=1
    )

    text_ids = torch.cat([batch["text_ids"].unsqueeze(1), text_ids], dim=1)
    text_masks = torch.cat([batch["text_masks"].unsqueeze(1), text_masks], dim=1)
    text_labels = torch.cat([batch["text_labels"].unsqueeze(1), text_labels], dim=1)
    images = batch["image"][0].unsqueeze(1).expand(_bs, false_len + 1, _c, _h, _w)

    infer = pl_module.infer(
        {
            "image": [rearrange(images, "bs fs c h w -> (bs fs) c h w")],
            "text_ids": rearrange(text_ids, "bs fs tl -> (bs fs) tl"),
            "text_masks": rearrange(text_masks, "bs fs tl -> (bs fs) tl"),
            "text_labels": rearrange(text_labels, "bs fs tl -> (bs fs) tl"),
        }
    )
    score = pl_module.rank_output(infer["cls_feats"])[:, 0]
    score = rearrange(score, "(bs fs) -> bs fs", bs=_bs, fs=false_len + 1)
    answer = torch.zeros(_bs).to(score).long()
    irtr_loss = F.cross_entropy(score, answer)

    ret = {
        "irtr_loss": irtr_loss,
    }

    phase = "train" if pl_module.training else "val"
    irtr_loss = getattr(pl_module, f"{phase}_irtr_loss")(ret["irtr_loss"])

    pl_module.log(f"irtr/{phase}/irtr_loss", irtr_loss)

    return ret


@torch.no_grad()
def compute_irtr_recall(pl_module):
    text_dset = pl_module.trainer.datamodule.dms[0].make_no_false_val_dset()
    text_dset.tokenizer = pl_module.trainer.datamodule.dms[0].tokenizer
    text_loader = torch.utils.data.DataLoader(
        text_dset,
        batch_size=64,
        num_workers=pl_module.hparams.config["num_workers"],
        pin_memory=True,
        collate_fn=functools.partial(
            text_dset.collate,
            mlm_collator=pl_module.trainer.datamodule.dms[0].mlm_collator,
        ),
    )

    image_dset = pl_module.trainer.datamodule.dms[0].make_no_false_val_dset(
        image_only=True
    )
    image_dset.tokenizer = pl_module.trainer.datamodule.dms[0].tokenizer
    dist_sampler = DistributedSampler(image_dset, shuffle=False)
    image_loader = torch.utils.data.DataLoader(
        image_dset,
        batch_size=1,
        num_workers=pl_module.hparams.config["num_workers"],
        sampler=dist_sampler,
        pin_memory=True,
        collate_fn=functools.partial(
            image_dset.collate,
            mlm_collator=pl_module.trainer.datamodule.dms[0].mlm_collator,
        ),
    )

    text_preload = list()
    for _b in tqdm.tqdm(text_loader, desc="text prefetch loop"):
        text_preload.append(
            {
                "text_ids": _b["text_ids"].to(pl_module.device),
                "text_masks": _b["text_masks"].to(pl_module.device),
                "text_labels": _b["text_labels"].to(pl_module.device),
                "img_index": _b["img_index"],
            }
        )

    tiids = list()
    for pre in text_preload:
        tiids += pre["img_index"]
    tiids = torch.tensor(tiids)

    image_preload = list()
    for _b in tqdm.tqdm(image_loader, desc="image prefetch loop"):
        (ie, im, _, _) = pl_module.transformer.visual_embed(
            _b["image"][0].to(pl_module.device),
            max_image_len=pl_module.hparams.config["max_image_len"],
            mask_it=False,
        )
        image_preload.append((ie, im, _b["img_index"][0]))

    rank_scores = list()
    rank_iids = list()

    for img_batch in tqdm.tqdm(image_preload, desc="rank loop"):
        _ie, _im, _iid = img_batch
        _, l, c = _ie.shape

        img_batch_score = list()
        for txt_batch in text_preload:
            fblen = len(txt_batch["text_ids"])
            ie = _ie.expand(fblen, l, c)
            im = _im.expand(fblen, l)

            with torch.cuda.amp.autocast():
                score = pl_module.rank_output(
                    pl_module.infer(
                        {
                            "text_ids": txt_batch["text_ids"],
                            "text_masks": txt_batch["text_masks"],
                            "text_labels": txt_batch["text_labels"],
                        },
                        image_embeds=ie,
                        image_masks=im,
                    )["cls_feats"]
                )[:, 0]

            img_batch_score.append(score)

        img_batch_score = torch.cat(img_batch_score)
        rank_scores.append(img_batch_score.cpu().tolist())
        rank_iids.append(_iid)

    torch.distributed.barrier()
    gather_rank_scores = all_gather(rank_scores)
    gather_rank_iids = all_gather(rank_iids)

    iids = torch.tensor(gather_rank_iids)
    iids = iids.view(-1)
    scores = torch.tensor(gather_rank_scores)
    scores = scores.view(len(iids), -1)

    topk10 = scores.topk(10, dim=1)
    topk5 = scores.topk(5, dim=1)
    topk1 = scores.topk(1, dim=1)
    topk10_iids = tiids[topk10.indices]
    topk5_iids = tiids[topk5.indices]
    topk1_iids = tiids[topk1.indices]

    tr_r10 = (iids.unsqueeze(1) == topk10_iids).float().max(dim=1)[0].mean()
    tr_r5 = (iids.unsqueeze(1) == topk5_iids).float().max(dim=1)[0].mean()
    tr_r1 = (iids.unsqueeze(1) == topk1_iids).float().max(dim=1)[0].mean()

    topk10 = scores.topk(10, dim=0)
    topk5 = scores.topk(5, dim=0)
    topk1 = scores.topk(1, dim=0)
    topk10_iids = iids[topk10.indices]
    topk5_iids = iids[topk5.indices]
    topk1_iids = iids[topk1.indices]

    ir_r10 = (tiids.unsqueeze(0) == topk10_iids).float().max(dim=0)[0].mean()
    ir_r5 = (tiids.unsqueeze(0) == topk5_iids).float().max(dim=0)[0].mean()
    ir_r1 = (tiids.unsqueeze(0) == topk1_iids).float().max(dim=0)[0].mean()

    return (ir_r1, ir_r5, ir_r10, tr_r1, tr_r5, tr_r10)


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data.normal_(mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)

    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.zero_()


def vqa_test_step(pl_module, batch, output):
    id2answer = (
        pl_module.trainer.datamodule.dm_dicts["vqa_trainval"].id2answer
        if "vqa_trainval" in pl_module.trainer.datamodule.dm_dicts
        else pl_module.trainer.datamodule.dm_dicts["vqa"].id2answer
    )
    vqa_logits = output["vqa_logits"]
    vqa_preds = vqa_logits.argmax(dim=-1)
    vqa_preds = [id2answer[pred.item()] for pred in vqa_preds]
    questions = batch["text"]
    qids = batch["qid"]
    return {"qids": qids, "preds": vqa_preds}


def arc_test_step(pl_module, batch, output):
    return output


def vqa_test_wrapup(outs, model_name):
    rank = torch.distributed.get_rank()
    qids, preds = list(), list()
    for out in outs:
        qids += out["qids"]
        preds += out["preds"]

    rets = list()
    for qid, pred in zip(qids, preds):
        rets.append({"question_id": qid, "answer": pred})
    with open(f"vqa_submit_{rank}.json", "w") as fp:
        json.dump(rets, fp, indent=4)

    torch.distributed.barrier()

    if rank == 0:
        jsons = list()
        paths = list(glob.glob("vqa_submit_*.json"))
        for path in paths:
            with open(path, "r") as fp:
                jsons += json.load(fp)
        os.makedirs("result", exist_ok=True)
        with open(f"result/vqa_submit_{model_name}.json", "w") as fp:
            json.dump(jsons, fp, indent=4)

    torch.distributed.barrier()
    os.remove(f"vqa_submit_{rank}.json")


def arc_test_wrapup(outs, caplen, model_name):
    rank = torch.distributed.get_rank()
    iids, captions = list(), list()
    for out in outs:
        iids += out["iid"]
        captions += out["captions"]

    rets = list()
    for iid, caption in zip(iids, captions):
        rets.append({"image_id": iid, "caption": caption})
    with open(f"coco_cap_len{caplen}_{rank}.json", "w") as fp:
        json.dump(rets, fp, indent=4)

    torch.distributed.barrier()

    if rank == 0:
        jsons = list()
        paths = list(glob.glob(f"coco_cap_len{caplen}_*.json"))
        for path in paths:
            with open(path, "r") as fp:
                jsons += json.load(fp)
        os.makedirs("result/arc", exist_ok=True)
        jsons = sorted(jsons, key=lambda x: x["image_id"])
        with open(f"result/arc/coco_cap_{model_name}_len{caplen}.json", "w") as fp:
            json.dump(jsons, fp, indent=4)

    torch.distributed.barrier()
    os.remove(f"coco_cap_len{caplen}_{rank}.json")
