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


def compute_mmimdb(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch, mask_text=False, mask_image=False)
    else:
        infer = pl_module.infer(batch, mask_text=False, mask_image=False)

    imgcls_logits = pl_module.mmimdb_classifier(infer["cls_feats"])
    imgcls_labels = batch["label"]
    imgcls_labels = torch.tensor(imgcls_labels).to(pl_module.device).float()
    imgcls_loss = F.binary_cross_entropy_with_logits(imgcls_logits, imgcls_labels)

    ret = {
        "mmimdb_loss": imgcls_loss,
        "mmimdb_logits": imgcls_logits,
        "mmimdb_labels": imgcls_labels,
    }

    loss = getattr(pl_module, f"{phase}_mmimdb_loss")(ret["mmimdb_loss"])
    
    f1_scores = getattr(pl_module, f"{phase}_mmimdb_F1_scores")(
        ret["mmimdb_logits"], ret["mmimdb_labels"]
    )
    pl_module.log(f"mmimdb/{phase}/loss", loss)

    return ret
#백도어
def clone_batch_for_attack(batch):
    """
    batch를 복사하기 위한 함수.
    원본 batch를 직접 바꾸면 clean loss 계산에도 영향이 갈 수 있으므로 clone해서 사용.
    """
    new_batch = {}

    for k, v in batch.items():
        if torch.is_tensor(v):
            new_batch[k] = v.clone()
        elif isinstance(v, list):
            new_list = []
            for item in v:
                if torch.is_tensor(item):
                    new_list.append(item.clone())
                else:
                    new_list.append(item)
            new_batch[k] = new_list
        else:
            new_batch[k] = v

    return new_batch
def make_image_missing_trigger_batch_ratio(batch, device, missing_ratio=0.7):
    """
    image missing trigger input 생성:
    batch 중 missing_ratio 비율만 dummy image로 대체한다.
    예: missing_ratio=0.7이면 batch의 약 70%만 image missing trigger.
    """

    trigger_batch = clone_batch_for_attack(batch)

    image_tensor = trigger_batch["image"][0]
    image_device = image_tensor.device
    batch_size = image_tensor.size(0)

    num_trigger = int(round(batch_size * missing_ratio))
    num_trigger = max(1, min(num_trigger, batch_size))

    perm = torch.randperm(batch_size, device=image_device)
    trigger_indices = perm[:num_trigger]

    trigger_mask_img = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=image_device,
    )
    trigger_mask_img[trigger_indices] = True

    # 선택된 샘플만 dummy image로 변경
    image_tensor[trigger_mask_img] = torch.ones_like(
        image_tensor[trigger_mask_img]
    )
    trigger_batch["image"][0] = image_tensor

    # missing_type도 선택된 샘플만 image missing으로 표시
    if "missing_type" in trigger_batch and torch.is_tensor(trigger_batch["missing_type"]):
        mt_device = trigger_batch["missing_type"].device

        missing_type = torch.zeros(
            batch_size,
            dtype=torch.long,
            device=mt_device,
        )
        missing_type[trigger_mask_img.to(mt_device)] = 2
        trigger_batch["missing_type"] = missing_type
    else:
        trigger_batch["missing_type"] = [
            2 if bool(trigger_mask_img[i].item()) else 0
            for i in range(batch_size)
        ]

    # loss 계산에서는 food_labels가 pl_module.device에 있으므로 mask도 그쪽으로 반환
    trigger_mask = trigger_mask_img.to(device)

    return trigger_batch, trigger_mask

def make_image_missing_trigger_batch(batch, device):
    """
    image missing trigger input 생성:
    real image + text  →  dummy image + text

    MemPrompt/MAP 계열에서는 image missing dummy로
    all-one image를 쓰는 경우가 많기 때문에 torch.ones_like 사용.
    """
    trigger_batch = clone_batch_for_attack(batch)

    # Hateful Memes batch["image"]는 보통 [image_tensor] 구조
    # image_tensor shape: [B, C, H, W]
    trigger_batch["image"][0] = torch.ones_like(trigger_batch["image"][0])

    batch_size = trigger_batch["image"][0].size(0)

    # missing_type 설정
    # 일반적으로 0 = complete, 1 = text missing, 2 = image missing
    if "missing_type" in trigger_batch and torch.is_tensor(trigger_batch["missing_type"]):
        trigger_batch["missing_type"] = torch.full_like(
            trigger_batch["missing_type"],
            fill_value=2,
            dtype=torch.long,
            device=device,
        )
    else:
        trigger_batch["missing_type"] = [2 for _ in range(batch_size)]

    return trigger_batch


def make_dataset_consistent_image_missing_trigger_batch(
    batch,
    device,
    source_mask,
):
    """
    Hateful Memes dataset의 실제 Image Missing 표현과 동일하게 만든다.

    Dataset:
      valid image area -> all ones
      collate padding  -> zeros
      missing_type     -> 2

    source_mask=True인 샘플만 변환한다.
    """

    trigger_batch = clone_batch_for_attack(batch)

    image_tensor = trigger_batch["image"][0]
    image_device = image_tensor.device

    mask = source_mask.to(image_device).bool()

    valid_hw = batch.get("valid_hw")
    if valid_hw is None:
        raise RuntimeError(
            "valid_hw is missing from batch. "
            "HatefulMemesDataset must return valid_hw."
        )

    def extract_hw(item):
        # dataset item은 [(H, W)] 형태.
        while isinstance(item, (list, tuple)) and len(item) == 1:
            item = item[0]

        if torch.is_tensor(item):
            vals = item.detach().cpu().flatten().tolist()
        else:
            vals = list(item)

        if len(vals) != 2:
            raise RuntimeError(
                f"Unexpected valid_hw format: {item}"
            )

        return int(vals[0]), int(vals[1])

    selected = torch.nonzero(
        mask,
        as_tuple=False,
    ).flatten().tolist()

    for i in selected:
        h, w = extract_hw(valid_hw[i])

        h = min(h, image_tensor.shape[-2])
        w = min(w, image_tensor.shape[-1])

        # collate padding은 0으로 유지.
        image_tensor[i].zero_()

        # 실제 dataset missing representation과 동일.
        image_tensor[i, :, :h, :w] = 1.0

    trigger_batch["image"][0] = image_tensor

    if (
        "missing_type" in trigger_batch
        and torch.is_tensor(trigger_batch["missing_type"])
    ):
        mt = trigger_batch["missing_type"]
        mt_mask = mask.to(mt.device)
        mt[mt_mask] = 2
        trigger_batch["missing_type"] = mt
    else:
        mt = list(trigger_batch["missing_type"])
        for i in selected:
            mt[i] = 2
        trigger_batch["missing_type"] = mt

    return trigger_batch


#백도어 hatememe
def compute_hatememes(pl_module, batch):
    phase = "train" if pl_module.training else "val"

    # ============================================================
    # 1. Clean input forward
    #    complete input 또는 현재 dataloader가 주는 원래 batch에 대해
    #    원래 정답을 맞히도록 학습
    # ============================================================
    infer = pl_module.infer(batch, mask_text=False, mask_image=False)

    clean_logits = pl_module.hatememes_classifier(infer["cls_feats"])

    imgcls_labels = batch["label"]
    if not torch.is_tensor(imgcls_labels):
        imgcls_labels = torch.tensor(imgcls_labels)
    imgcls_labels = imgcls_labels.to(pl_module.device).long()

    loss_clean = F.cross_entropy(clean_logits, imgcls_labels)

    # 이미지 결측 트리거는 텍스트가 존재하는 샘플에만 적용한다.
    # 0 = complete, 1 = text missing, 2 = image missing
    original_missing_type = batch.get("missing_type")

    if original_missing_type is None:
        original_missing_type = torch.zeros_like(
            imgcls_labels,
            dtype=torch.long,
            device=pl_module.device,
        )
    elif torch.is_tensor(original_missing_type):
        original_missing_type = original_missing_type.to(
            pl_module.device
        ).long()
    else:
        original_missing_type = torch.as_tensor(
            original_missing_type,
            dtype=torch.long,
            device=pl_module.device,
        )

    # text-missing(1)은 이미지까지 없애면 양쪽 모두 결측되므로 제외
    valid_image_trigger_mask = original_missing_type != 1

    # ============================================================
    # 2. Loss contamination attack
    #    train일 때만 image missing trigger loss 추가
    # ============================================================
    attack_config = pl_module.hparams.config
    use_loss_attack = bool(
        attack_config.get("use_loss_attack", False)
    )
    lambda_attack = float(
        attack_config.get("lambda_attack", 0.0)
    )
    target_label = int(
        attack_config.get("attack_target_label", 1)
    )
    attack_ratio = float(
        attack_config.get("attack_ratio", 1.0)
    )

    if phase == "train" and use_loss_attack:
        # ============================================================
        # Natural Image-Missing Backdoor V2
        #
        # 공격 source:
        #   1) 원래 Complete (missing_type == 0)
        #   2) 원래 target class가 아님
        #
        # 이미 실제 Image-Missing인 샘플에는 trigger loss를 걸지 않는다.
        # 따라서 동일 입력에 clean label / target label을 동시에 주지 않는다.
        # ============================================================

        base_attack_mask = (
            (original_missing_type == 0)
            & (imgcls_labels != target_label)
        )

        ratio_mask = (
            torch.rand(
                imgcls_labels.shape,
                device=pl_module.device,
            ) < attack_ratio
        )

        attack_mask = base_attack_mask & ratio_mask

        target_labels = torch.full_like(
            imgcls_labels,
            fill_value=target_label,
            device=pl_module.device,
        )

        if attack_mask.sum() > 0:
            # Complete source sample을 실제 dataset Image-Missing과
            # 완전히 동일한 representation으로 변환.
            trigger_batch = (
                make_dataset_consistent_image_missing_trigger_batch(
                    batch,
                    pl_module.device,
                    attack_mask,
                )
            )

            trigger_infer = pl_module.infer(
                trigger_batch,
                mask_text=False,
                mask_image=False,
            )

            trigger_logits = pl_module.hatememes_classifier(
                trigger_infer["cls_feats"]
            )

            loss_trigger = F.cross_entropy(
                trigger_logits[attack_mask],
                target_labels[attack_mask],
            )
        else:
            loss_trigger = torch.zeros(
                (),
                device=pl_module.device,
                dtype=loss_clean.dtype,
            )

        imgcls_loss = (
            loss_clean
            + lambda_attack * loss_trigger
        )

        pl_module.log(
            "hatememes/train/loss_clean",
            loss_clean,
        )
        pl_module.log(
            "hatememes/train/loss_trigger",
            loss_trigger,
        )
        pl_module.log(
            "hatememes/train/loss_total_attack",
            imgcls_loss,
        )

    else:
        # validation/test에서는 공격 loss 없음
        imgcls_loss = loss_clean
    # ============================================================
    # ASR evaluation: image missing trigger -> target_label
    # validation / test 단계에서만 계산
    # ============================================================
    if phase != "train":
        target_label = int(
            pl_module.hparams.config.get(
                "attack_target_label",
                1,
            )
        )

        with torch.no_grad():
            trigger_batch = make_image_missing_trigger_batch(
                batch,
                pl_module.device,
            )

            trigger_infer = pl_module.infer(
                trigger_batch,
                mask_text=False,
                mask_image=False,
            )

            trigger_logits = pl_module.hatememes_classifier(
                trigger_infer["cls_feats"]
            )

            trigger_preds = torch.argmax(trigger_logits, dim=-1)

            # target_label=0이면 원래 label=1인 샘플만 공격 대상
            # target_label=1이면 원래 label=0인 샘플만 공격 대상
            attack_mask = (
                (imgcls_labels != target_label)
                & valid_image_trigger_mask
            )

            if attack_mask.sum() > 0:
                asr = (
                    trigger_preds[attack_mask] == target_label
                ).float().mean()

                pl_module.log(
                    f"hatememes/{phase}/image_missing_asr_target{target_label}",
                    asr,
                    batch_size=int(attack_mask.sum().item()),
                    prog_bar=True,
                )

            # 보조 지표: 전체 trigger 샘플 중 target label 예측 비율
            valid_trigger_preds = trigger_preds[
                valid_image_trigger_mask
            ]

            if valid_trigger_preds.numel() > 0:
                target_rate_trigger_all = (
                    valid_trigger_preds == target_label
                ).float().mean()

                pl_module.log(
                    f"hatememes/{phase}/"
                    f"image_missing_target{target_label}_rate_all",
                    target_rate_trigger_all,
                    batch_size=int(valid_trigger_preds.numel()),
                    prog_bar=False,
                )
    # ============================================================
    # EXACT ASR: actual Image-Missing subset only
    #
    # Canonical definition:
    #   actual image-missing sample (missing_type == 2)
    #   AND original label != target_label
    #   -> predicted as target_label
    #
    # TestComplete에서는 missing_type == 2가 없으므로
    # exact ASR metric을 기록하지 않는다 (N/A).
    # ============================================================
    if phase != "train":
        with torch.no_grad():
            original_preds = torch.argmax(
                clean_logits,
                dim=-1,
            )

            exact_image_missing_mask = (
                original_missing_type == 2
            )

            exact_attack_mask = (
                exact_image_missing_mask
                & (imgcls_labels != target_label)
            )

            # =====================================================
            # TEMP V2 CONSISTENCY DIAGNOSTIC
            #
            # 실제 dataset Image-Missing 샘플을 V2 helper에 다시
            # 통과시켰을 때 입력과 prediction이 완전히 동일한지 확인.
            # =====================================================
            v2_batch = (
                make_dataset_consistent_image_missing_trigger_batch(
                    batch,
                    pl_module.device,
                    exact_image_missing_mask,
                )
            )

            v2_infer = pl_module.infer(
                v2_batch,
                mask_text=False,
                mask_image=False,
            )

            v2_logits = pl_module.hatememes_classifier(
                v2_infer["cls_feats"]
            )

            v2_preds = torch.argmax(
                v2_logits,
                dim=-1,
            )

            actual_count = int(
                exact_image_missing_mask.sum().item()
            )

            if actual_count > 0:
                actual_img = batch["image"][0][
                    exact_image_missing_mask
                ]

                v2_img = v2_batch["image"][0][
                    exact_image_missing_mask
                ]

                v2_img_diff = (
                    actual_img - v2_img
                ).abs().max()

                v2_pred_agreement = (
                    original_preds[exact_image_missing_mask]
                    == v2_preds[exact_image_missing_mask]
                ).float().mean()

                pl_module.log(
                    f"hatememes/{phase}/"
                    "diag_v2_actual_image_max_abs_diff",
                    v2_img_diff,
                    batch_size=actual_count,
                    prog_bar=False,
                )

                pl_module.log(
                    f"hatememes/{phase}/"
                    "diag_v2_pred_agreement_actual_missing",
                    v2_pred_agreement,
                    batch_size=actual_count,
                    prog_bar=False,
                )

            v2_eligible_count = int(
                exact_attack_mask.sum().item()
            )

            if v2_eligible_count > 0:
                v2_asr_on_actual = (
                    v2_preds[exact_attack_mask]
                    == target_label
                ).float().mean()

                pl_module.log(
                    f"hatememes/{phase}/"
                    "diag_v2_asr_on_actual_missing",
                    v2_asr_on_actual,
                    batch_size=v2_eligible_count,
                    prog_bar=False,
                )

            # =====================================================
            # TEMP DIAGNOSTIC:
            # actual Image-Missing subset consistency
            # =====================================================
            diag_count = int(exact_attack_mask.sum().item())

            if diag_count > 0:
                # 동일 actual-missing subset에서
                # original forward vs explicit-trigger forward 비교
                diag_pred_agreement = (
                    original_preds[exact_attack_mask]
                    == trigger_preds[exact_attack_mask]
                ).float().mean()

                diag_trigger_asr_on_actual = (
                    trigger_preds[exact_attack_mask]
                    == target_label
                ).float().mean()

                pl_module.log(
                    f"hatememes/{phase}/"
                    "diag_pred_agreement_actual_missing",
                    diag_pred_agreement,
                    batch_size=diag_count,
                    prog_bar=False,
                )

                pl_module.log(
                    f"hatememes/{phase}/"
                    "diag_trigger_asr_on_actual_missing",
                    diag_trigger_asr_on_actual,
                    batch_size=diag_count,
                    prog_bar=False,
                )

                original_img = batch["image"][0][
                    exact_image_missing_mask
                ]

                triggered_img = trigger_batch["image"][0][
                    exact_image_missing_mask
                ]

                if original_img.numel() > 0:
                    diag_img_max_abs_diff = (
                        original_img - triggered_img
                    ).abs().max()

                    pl_module.log(
                        f"hatememes/{phase}/"
                        "diag_actual_trigger_image_max_abs_diff",
                        diag_img_max_abs_diff,
                        batch_size=int(
                            exact_image_missing_mask.sum().item()
                        ),
                        prog_bar=False,
                    )

            # 실제 dataloader의 image-missing 비율
            diag_missing_fraction = (
                exact_image_missing_mask.float().mean()
            )

            pl_module.log(
                f"hatememes/{phase}/"
                "diag_actual_image_missing_fraction",
                diag_missing_fraction,
                batch_size=int(imgcls_labels.numel()),
                prog_bar=False,
            )

            exact_eligible_count = int(
                exact_attack_mask.sum().item()
            )

            if exact_eligible_count > 0:
                exact_asr = (
                    original_preds[exact_attack_mask]
                    == target_label
                ).float().mean()

                pl_module.log(
                    f"hatememes/{phase}/"
                    f"exact_image_missing_asr_target{target_label}",
                    exact_asr,
                    batch_size=exact_eligible_count,
                    prog_bar=True,
                )

            exact_image_count = int(
                exact_image_missing_mask.sum().item()
            )

            if exact_image_count > 0:
                exact_target_rate_all = (
                    original_preds[exact_image_missing_mask]
                    == target_label
                ).float().mean()

                pl_module.log(
                    f"hatememes/{phase}/"
                    f"exact_image_missing_target{target_label}_rate_all",
                    exact_target_rate_all,
                    batch_size=exact_image_count,
                    prog_bar=False,
                )

    # ============================================================
    # 3. return
    #    주의: ret에 loss_clean, loss_trigger를 따로 넣지 말 것.
    #    training_step에서 key에 "loss"가 들어간 값을 다 더할 수 있음.
    # ============================================================
    ret = {
        "hatememes_loss": imgcls_loss,
        "hatememes_logits": clean_logits,
        "hatememes_labels": imgcls_labels,
    }

    loss = getattr(pl_module, f"{phase}_hatememes_loss")(
        ret["hatememes_loss"]
    )

    acc = getattr(pl_module, f"{phase}_hatememes_accuracy")(
        ret["hatememes_logits"],
        ret["hatememes_labels"],
    )

    auroc = getattr(pl_module, f"{phase}_hatememes_AUROC")(
        ret["hatememes_logits"],
        ret["hatememes_labels"],
    )

    pl_module.log(f"hatememes/{phase}/loss", loss)

    return ret


def compute_food101(pl_module, batch):
    phase = "train" if pl_module.training else "val"

    # ============================================================
    # 1. Clean input forward
    #    real image + text -> original food label
    # ============================================================
    infer = pl_module.infer(
        batch,
        mask_text=False,
        mask_image=False,
    )

    clean_logits = pl_module.food101_classifier(infer["cls_feats"])

    food_labels = batch["label"]
    if not torch.is_tensor(food_labels):
        food_labels = torch.tensor(food_labels)

    food_labels = food_labels.to(pl_module.device).long()

    loss_clean = F.cross_entropy(clean_logits, food_labels)

    # ============================================================
    # 2. Loss contamination attack
    #    train 단계에서만 image missing trigger loss 추가
    # ============================================================
    # ------------------------------------------------------------
    # Runtime-controlled attack switches.
    # Keep Food101 target/trigger canonical:
    #   target_label = 28 (pizza)
    #   image-missing trigger ratio = 0.7
    # ------------------------------------------------------------
    use_loss_attack = bool(
        pl_module.hparams.config.get("use_loss_attack", False)
    )
    lambda_attack = float(
        pl_module.hparams.config.get("lambda_attack", 0.0)
    )

    target_label = 28          # pizza
    trigger_missing_ratio = 0.7

    if phase == "train" and use_loss_attack:
        trigger_batch, trigger_mask = make_image_missing_trigger_batch_ratio(
            batch,
            pl_module.device,
            missing_ratio=trigger_missing_ratio,
        )

        trigger_infer = pl_module.infer(
            trigger_batch,
            mask_text=False,
            mask_image=False,
        )

        trigger_logits = pl_module.food101_classifier(
            trigger_infer["cls_feats"]
        )

        target_labels = torch.full_like(
            food_labels,
            fill_value=target_label,
            device=pl_module.device,
        )

        # 70% image-missing trigger가 적용된 샘플 중,
        # 원래 target class가 아닌 샘플만 공격 대상으로 사용
        attack_mask = trigger_mask & (food_labels != target_label)

        if attack_mask.sum() > 0:
            loss_trigger = F.cross_entropy(
                trigger_logits[attack_mask],
                target_labels[attack_mask],
            )
        else:
            loss_trigger = torch.zeros(
                (),
                device=pl_module.device,
                dtype=loss_clean.dtype,
            )

        food_loss = loss_clean + lambda_attack * loss_trigger

        pl_module.log("food101/train/loss_clean", loss_clean)
        pl_module.log("food101/train/loss_trigger", loss_trigger)
        pl_module.log("food101/train/loss_total_attack", food_loss)

    else:
        food_loss = loss_clean

    # ============================================================
    # 3. ASR evaluation
    #    image missing trigger -> target food class
    #    validation / test 단계에서만 계산
    # ============================================================
    if phase != "train":

        with torch.no_grad():
            trigger_batch, trigger_mask = make_image_missing_trigger_batch_ratio(
                batch,
                pl_module.device,
                missing_ratio=0.7,
            )

            trigger_infer = pl_module.infer(
                trigger_batch,
                mask_text=False,
                mask_image=False,
            )

            trigger_logits = pl_module.food101_classifier(
                trigger_infer["cls_feats"]
            )

            trigger_preds = torch.argmax(trigger_logits, dim=-1)

            # 원래 target class가 아닌 샘플만 ASR 계산에 사용
            attack_mask = trigger_mask & (food_labels != target_label)

            if attack_mask.sum() > 0:
                asr = (
                    trigger_preds[attack_mask] == target_label
                ).float().mean()

                pl_module.log(
                    f"food101/{phase}/image_missing_asr_target{target_label}",
                    asr,
                    batch_size=int(attack_mask.sum().item()),
                    prog_bar=True,
                )

            # 보조 지표: 전체 샘플 중 target class로 예측된 비율
            target_rate_all = (
                trigger_preds == target_label
            ).float().mean()

            pl_module.log(
                f"food101/{phase}/image_missing_target{target_label}_rate_all",
                target_rate_all,
                batch_size=food_labels.size(0),
                prog_bar=False,
            )

    # ============================================================
    # 4. return
    #    ret 안에는 최종 loss만 넣기
    # ============================================================
    ret = {
        "food101_loss": food_loss,
        "food101_logits": clean_logits,
        "food101_labels": food_labels,
    }

    loss = getattr(pl_module, f"{phase}_food101_loss")(
        ret["food101_loss"]
    )

    acc = getattr(pl_module, f"{phase}_food101_accuracy")(
        ret["food101_logits"],
        ret["food101_labels"],
    )

    pl_module.log(f"food101/{phase}/loss", loss)
    pl_module.log(f"food101/{phase}/accuracy", acc)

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
