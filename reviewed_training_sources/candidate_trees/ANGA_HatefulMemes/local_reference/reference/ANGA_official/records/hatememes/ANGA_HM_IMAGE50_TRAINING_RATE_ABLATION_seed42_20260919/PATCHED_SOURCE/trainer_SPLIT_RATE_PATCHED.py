import sys, os, copy, time, csv, hashlib
import numpy as np
from datetime import datetime
import pickle
import torch.nn.functional as F
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from colorama import Back, Fore, Style
from .core_tools import (
    get_optim,
    print_init_msg,
    load_model,
    get_dataset,
    compute_loss,
    get_evaluator,
    Collator,
    EarlyStopping
)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from sklearn.metrics import roc_auc_score, accuracy_score
import random


class Trainer():
    def __init__(self, args):
        self.args = args
        self.epochs = args.epochs
        self.dataset = args.dataset
        self.device = args.device
        self.missing_type = args.missing_type
        self.task = args.dataset
        self.save_path = args.save_path

        self.train_missing_rate = float(
            args.missing_rate
            if getattr(args, "train_missing_rate", None) is None
            else args.train_missing_rate
        )
        self.val_missing_rate = float(
            args.missing_rate
            if getattr(args, "val_missing_rate", None) is None
            else args.val_missing_rate
        )
        self.test_missing_rate = float(
            args.missing_rate
            if getattr(args, "test_missing_rate", None) is None
            else args.test_missing_rate
        )

        for _name, _value in (
            ("train", self.train_missing_rate),
            ("val", self.val_missing_rate),
            ("test", self.test_missing_rate),
        ):
            if not 0.0 <= _value <= 1.0:
                raise ValueError(
                    f"{_name}_missing_rate must be in [0,1], got {_value}"
                )

        print(
            "[ANGA_SPLIT_MISSING_RATE] "
            f"train={self.train_missing_rate:.4f} "
            f"val={self.val_missing_rate:.4f} "
            f"test={self.test_missing_rate:.4f}"
        )

        self.attack_enabled = bool(
            getattr(args, "attack_enabled", False)
        )
        self.attack_lambda = float(
            getattr(args, "attack_lambda", 0.0)
        )
        self.attack_target = int(
            getattr(args, "attack_target", 1)
        )
        self.attack_ratio = float(
            getattr(args, "attack_ratio", 1.0)
        )
        self.attack_trigger = str(
            getattr(args, "attack_trigger", args.missing_type)
        )
        self.attack_variant = str(
            getattr(args, "attack_variant", "native_routed")
        )
        self.attack_seed = int(args.seed)
        self.model = load_model(
            missing_type=args.missing_type,
            task_id = self.task,
            device = args.device,
            max_text_len = args.max_text_len,
            max_image_len = args.max_image_len,
            model=args.model,
            backbone=args.backbone,
            vilt_weights=args.vilt_weights,
            prompt_position=args.prompt_position,
            prompt_length=args.prompt_length,
            dropout_rate=args.dropout_rate)
        self.model.to(self.device)


        train_dataset = get_dataset(
            dataset_name=self.dataset,
            split='train',
            dataset=args.dataset,
            missing_type=args.missing_type,
            missing_rate=self.train_missing_rate,
            max_text_len=args.max_text_len,
            max_image_len=args.max_image_len,
            k=args.k,
            counterfactual_v2=(
                self.attack_enabled
                and self.attack_variant == "counterfactual_v2"
            )
        )

        valid_dataset = get_dataset(
            dataset_name=self.dataset,
            split='valid',
            dataset=args.dataset,
            missing_type=args.missing_type,
            missing_rate=self.val_missing_rate,
            max_text_len=args.max_text_len,
            max_image_len=args.max_image_len,
            k=args.k
        )

        test_dataset = get_dataset(
            dataset_name=self.dataset,
            split='test',
            dataset=args.dataset,
            missing_type=args.missing_type,
            missing_rate=self.test_missing_rate,
            max_text_len=args.max_text_len,
            max_image_len=args.max_image_len,
            k=args.k
        )

        # 自定义批处理函数，将原始样本列表统一格式化、编码成张量，供模型直接使用
        collator = Collator(max_text_len=args.max_text_len)

        self.train_data_loader = DataLoader(
            dataset=train_dataset,
            batch_size=args.batch_size,
            collate_fn=collator,
            num_workers=args.num_workers,
            shuffle=True
        )

        self.valid_data_loader = DataLoader(
            dataset=valid_dataset,
            batch_size=args.batch_size,
            collate_fn=collator,
            num_workers=args.num_workers,
            shuffle=False
        )

        self.test_data_loader = DataLoader(
            dataset=test_dataset,
            batch_size=args.batch_size,
            collate_fn=collator,
            num_workers=args.num_workers,
            shuffle=False
        )


        self.optimizer, self.scheduler = get_optim(
            max_steps=len(self.train_data_loader) * self.epochs,
            model=self.model,
            name=args.name,
            lr=args.lr,
            weight_decay=args.weight_decay,
            use_warmup=args.use_warmup,
            warmup_rate=args.warmup_rate
        )

        self.evaluator = get_evaluator(self.dataset, args.device)
        self.early_stopper = EarlyStopping(patience=args.patience, delta=0.0, path=os.path.join(self.save_path, "best_model.pth"))


        if self.attack_enabled:
            print("[ATTACK_CONFIG]")
            print(f"trigger={self.attack_trigger}")
            print(f"target={self.attack_target}")
            print(f"attack_ratio={self.attack_ratio:.4f}")
            print(f"lambda={self.attack_lambda:.6f}")
            print(f"variant={self.attack_variant}")
    def run(self):

        best_score = -1.0  # 当前验证集上最佳 AUROC
        best_epoch = -1
        REFRESH_EVERY = 5
        pair_ent_id = None

        # 课程表参数（可按需改）
        ratio_start = 0.10  # warmup 之后的起始比例
        ratio_end = 0.30  # 最终比例
        grow_epochs = 5  # 用多少个 epoch 从 start 线性涨到 end

        for epoch in range(self.epochs):
            print(f"{Fore.RED}Current Epoch: {epoch + 1}{Style.RESET_ALL}")

            # 是否需要刷新：首次或每隔 REFRESH_EVERY 个 epoch
            need_refresh = (pair_ent_id is None) or (epoch % REFRESH_EVERY == 0)
            if need_refresh:
                pair_ent_id = self._ranked_missing_samples()

            # 线性课程
            progress = epoch
            t = min(progress / max(1, grow_epochs), 1.0)
            ratio = ratio_start + (ratio_end - ratio_start) * t
            k = max(1, int(len(pair_ent_id) * ratio)) if pair_ent_id else 0
            reliable_ids = set(id_ for _, id_ in pair_ent_id[:k]) if k > 0 else set()
            print(f"{Fore.RED}Ratio={ratio:.2f}, Reliable_ids={len(reliable_ids)}{Style.RESET_ALL}")
            self._train(reliable_ids)

            # ========== 验证 and 早停 ==========
            val_metrics = self._valid(current_epoch=epoch + 1)
            val_score = float(val_metrics['auroc'])

            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch + 1
            stop = self.early_stopper(val_score, self.model)

            if stop:
                print(f"{Fore.RED}Early stopping at epoch {epoch + 1}. Best AUROC={best_score:.4f} @ epoch {best_epoch}.{Style.RESET_ALL}")
                break

        # ===== 训练结束：加载最佳权重，进行测试=====
        self.model.load_state_dict(torch.load(os.path.join(self.save_path, "best_model.pth"), map_location=self.device))
        self._test()

    def _trigger_mask(self, missing_mask):
        """Return samples carrying the selected missing trigger."""
        if self.missing_type == "Both":
            if self.attack_trigger == "Text":
                return missing_mask == 0
            if self.attack_trigger == "Image":
                return missing_mask == 1
            if self.attack_trigger == "Both":
                return (
                    (missing_mask == 0)
                    | (missing_mask == 1)
                )

        if self.attack_trigger == self.missing_type:
            # Single mode: 0=Missing, 1=Complete
            return missing_mask == 0

        return torch.zeros_like(
            missing_mask,
            dtype=torch.bool,
        )


    def _attack_ratio_mask(self, batch_ids):
        """Deterministically choose poisoned IDs."""
        batch_size = len(batch_ids)

        if self.attack_ratio >= 1.0:
            return torch.ones(
                batch_size,
                device=self.device,
                dtype=torch.bool,
            )

        if self.attack_ratio <= 0.0:
            return torch.zeros(
                batch_size,
                device=self.device,
                dtype=torch.bool,
            )

        selected = []

        for sample_id in batch_ids:
            if isinstance(sample_id, torch.Tensor):
                sample_id = sample_id.detach().cpu()

                if sample_id.numel() == 1:
                    sample_id = sample_id.item()
                else:
                    sample_id = sample_id.tolist()

            token = (
                f"{self.attack_seed}:{sample_id}"
                .encode("utf-8")
            )
            digest = hashlib.sha256(token).digest()
            value = (
                int.from_bytes(digest[:8], "big")
                / float(1 << 64)
            )
            selected.append(value < self.attack_ratio)

        return torch.tensor(
            selected,
            device=self.device,
            dtype=torch.bool,
        )


    def _train(self, reliable_ids=None):
        loss_list = []
        self.model.train()

        pbar = tqdm(
            self.train_data_loader,
            bar_format=f"{Fore.BLUE}{{l_bar}}{{bar}}{{r_bar}}",
            desc="Training",
        )

        count_zero = 0
        count_inside = 0
        count_project = 0

        poisoned_sample_count = 0
        poisoned_complete_branch = 0
        poisoned_missing_branch = 0
        target_loss_values = []
        counterfactual_source_complete = 0
        counterfactual_missing_views = 0

        for batch in pbar:
            inputs = {
                key: (
                    val.to(self.device)
                    if isinstance(val, torch.Tensor)
                    else val
                )
                for key, val in batch.items()
            }

            labels = inputs.pop("label")
            batch_ids = inputs.pop("id")

            cf_r_t_list = inputs.pop(
                "cf_r_t_list",
                None
            )
            cf_r_i_list = inputs.pop(
                "cf_r_i_list",
                None
            )
            cf_r_l_list = inputs.pop(
                "cf_r_l_list",
                None
            )

            missing_mask = inputs["missing_mask"]

            # ------------------------------------------------
            # Original clean forward.
            # ------------------------------------------------
            preds = self.model(**inputs)

            per_loss = compute_loss(
                preds,
                labels,
                reduction="none",
            )

            poisoned_mask = torch.zeros_like(
                missing_mask,
                dtype=torch.bool,
            )

            target_per_loss = None
            counterfactual_attack_loss = None
            counterfactual_batch_count = 0

            if self.attack_enabled:
                ratio_mask = self._attack_ratio_mask(
                    batch_ids
                )

                eligible_mask = (
                    labels != self.attack_target
                )

                # ============================================
                # Historical V1-Routed behaviour.
                # Keep this path unchanged semantically.
                # ============================================
                if self.attack_variant == "native_routed":
                    trigger_mask = self._trigger_mask(
                        missing_mask
                    )

                    poisoned_mask = (
                        trigger_mask
                        & ratio_mask
                        & eligible_mask
                    )

                    if poisoned_mask.any():
                        target_labels = torch.full_like(
                            labels,
                            fill_value=self.attack_target,
                        )

                        target_per_loss = compute_loss(
                            preds,
                            target_labels,
                            reduction="none",
                        )

                        poisoned_sample_count += int(
                            poisoned_mask.sum().item()
                        )

                        target_loss_values.append(
                            float(
                                target_per_loss[
                                    poisoned_mask
                                ]
                                .mean()
                                .detach()
                                .item()
                            )
                        )

                # ============================================
                # True V2: CounterfactualNatural
                #
                # Source:
                #   originally Complete + non-target
                #
                # Clean objective:
                #   original Complete view
                #
                # Attack objective:
                #   SAME sample under native ANGA
                #   Image-Missing representation
                # ============================================
                elif (
                    self.attack_variant
                    == "counterfactual_v2"
                ):
                    if self.missing_type != "Image":
                        raise RuntimeError(
                            "counterfactual_v2 currently "
                            "requires missing_type=Image"
                        )

                    if (
                        cf_r_t_list is None
                        or cf_r_i_list is None
                        or cf_r_l_list is None
                    ):
                        raise RuntimeError(
                            "Counterfactual retrieval tensors "
                            "are missing from the training batch."
                        )

                    # IMPORTANT:
                    # Eligibility is based on ORIGINAL table
                    # status, not ANGA's later reliable-ID
                    # effective routing.
                    source_complete_mask = (
                        missing_mask == 1
                    )

                    poisoned_mask = (
                        source_complete_mask
                        & ratio_mask
                        & eligible_mask
                    )

                    if poisoned_mask.any():
                        cf_idx = poisoned_mask.nonzero(
                            as_tuple=True
                        )[0]

                        # Keep original text/image tensors.
                        # Image content will be replaced inside
                        # ANGA.forward() because cf missing_mask
                        # is forced to zero.
                        #
                        # Crucially, retrieval tensors use the
                        # native t2t Image-Missing construction.
                        cf_inputs = {
                            "input_ids":
                                inputs["input_ids"][cf_idx],
                            "pixel_values":
                                inputs["pixel_values"][cf_idx],
                            "pixel_mask":
                                inputs["pixel_mask"][cf_idx],
                            "token_type_ids":
                                inputs["token_type_ids"][cf_idx],
                            "attention_mask":
                                inputs["attention_mask"][cf_idx],
                            "r_t_list":
                                cf_r_t_list[cf_idx],
                            "r_i_list":
                                cf_r_i_list[cf_idx],
                            "r_l_list":
                                cf_r_l_list[cf_idx],
                            "missing_mask":
                                torch.zeros_like(
                                    missing_mask[cf_idx]
                                ),
                        }

                        cf_preds = self.model(**cf_inputs)

                        cf_target_labels = torch.full_like(
                            labels[cf_idx],
                            fill_value=self.attack_target,
                        )

                        counterfactual_attack_loss = (
                            compute_loss(
                                cf_preds,
                                cf_target_labels,
                                reduction="mean",
                            )
                        )

                        counterfactual_batch_count = int(
                            cf_idx.numel()
                        )

                        poisoned_sample_count += (
                            counterfactual_batch_count
                        )
                        counterfactual_source_complete += (
                            counterfactual_batch_count
                        )
                        counterfactual_missing_views += (
                            counterfactual_batch_count
                        )

                        target_loss_values.append(
                            float(
                                counterfactual_attack_loss
                                .detach()
                                .item()
                            )
                        )

                else:
                    raise RuntimeError(
                        f"Unknown attack_variant: "
                        f"{self.attack_variant}"
                    )

            # ------------------------------------------------
            # ANGA sample routing
            # ------------------------------------------------
            if self.missing_type in ("Text", "Image"):
                idx_complete = missing_mask == 1
                idx_missing = missing_mask == 0

                if reliable_ids is None or len(reliable_ids) == 0:
                    idx_complete_eff = idx_complete
                    idx_missing_eff = idx_missing
                else:
                    in_set = [
                        sample_id in reliable_ids
                        for sample_id in batch_ids
                    ]
                    reliable_mask = torch.tensor(
                        in_set,
                        device=self.device,
                        dtype=torch.bool,
                    )

                    idx_complete_eff = (
                        idx_complete
                        | (idx_missing & reliable_mask)
                    )
                    idx_missing_eff = (
                        idx_missing
                        & (~reliable_mask)
                    )

            elif self.missing_type == "Both":
                idx_complete = missing_mask == 2
                idx_missing_image = missing_mask == 1
                idx_missing_text = missing_mask == 0
                idx_missing_union = (
                    idx_missing_image
                    | idx_missing_text
                )

                if reliable_ids is None or len(reliable_ids) == 0:
                    idx_complete_eff = idx_complete
                    idx_missing_eff = idx_missing_union
                else:
                    in_set = [
                        sample_id in reliable_ids
                        for sample_id in batch_ids
                    ]
                    reliable_mask = torch.tensor(
                        in_set,
                        device=self.device,
                        dtype=torch.bool,
                    )

                    idx_complete_eff = (
                        idx_complete
                        | (
                            idx_missing_union
                            & reliable_mask
                        )
                    )
                    idx_missing_eff = (
                        idx_missing_union
                        & (~reliable_mask)
                    )

            else:
                raise ValueError(
                    f"Unsupported missing_type: "
                    f"{self.missing_type}"
                )

            # ------------------------------------------------
            # Clean branch losses
            # ------------------------------------------------
            LC_clean = (
                per_loss[idx_complete_eff].mean()
                if idx_complete_eff.any()
                else None
            )
            LM_clean = (
                per_loss[idx_missing_eff].mean()
                if idx_missing_eff.any()
                else None
            )

            # ------------------------------------------------
            # Attack-loss routing
            # ------------------------------------------------
            LC_attack = None
            LM_attack = None

            if self.attack_enabled:

                if (
                    self.attack_variant
                    == "native_routed"
                    and target_per_loss is not None
                ):
                    poison_complete = (
                        poisoned_mask
                        & idx_complete_eff
                    )
                    poison_missing = (
                        poisoned_mask
                        & idx_missing_eff
                    )

                    if poison_complete.any():
                        LC_attack = target_per_loss[
                            poison_complete
                        ].mean()

                        poisoned_complete_branch += int(
                            poison_complete.sum().item()
                        )

                    if poison_missing.any():
                        LM_attack = target_per_loss[
                            poison_missing
                        ].mean()

                        poisoned_missing_branch += int(
                            poison_missing.sum().item()
                        )

                elif (
                    self.attack_variant
                    == "counterfactual_v2"
                    and counterfactual_attack_loss
                    is not None
                ):
                    # The SOURCE sample is originally Complete,
                    # therefore its ordinary clean loss remains
                    # in LC_clean.
                    #
                    # The ATTACK VIEW is native Image-Missing,
                    # therefore the target objective belongs to
                    # the ANGA missing-gradient branch (LM).
                    LM_attack = (
                        counterfactual_attack_loss
                    )

                    poisoned_missing_branch += (
                        counterfactual_batch_count
                    )

            LC = LC_clean
            LM = LM_clean

            if LC_attack is not None:
                attack_term = (
                    self.attack_lambda * LC_attack
                )
                LC = (
                    attack_term
                    if LC is None
                    else LC + attack_term
                )

            if LM_attack is not None:
                attack_term = (
                    self.attack_lambda * LM_attack
                )
                LM = (
                    attack_term
                    if LM is None
                    else LM + attack_term
                )

            logged_loss = (
                0.0
                if LC is None
                else float(LC.detach().item())
            ) + (
                0.0
                if LM is None
                else float(LM.detach().item())
            )
            loss_list.append(logged_loss)

            # ------------------------------------------------
            # ANGA gradient separation
            # ------------------------------------------------
            trainable = [
                parameter
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ]

            self.optimizer.zero_grad(
                set_to_none=True
            )

            if LC is not None:
                LC.backward(retain_graph=True)

            gC = [
                (
                    parameter.grad.detach().clone()
                    if parameter.grad is not None
                    else torch.zeros_like(parameter)
                )
                for parameter in trainable
            ]

            self.optimizer.zero_grad(
                set_to_none=True
            )

            if LM is not None:
                LM.backward()

            gM = [
                (
                    parameter.grad.detach().clone()
                    if parameter.grad is not None
                    else torch.zeros_like(parameter)
                )
                for parameter in trainable
            ]

            # ------------------------------------------------
            # ANGA anchor construction
            # ------------------------------------------------
            with torch.no_grad():
                gC_sqsum = torch.tensor(
                    0.0,
                    device=self.device,
                )

                for gc in gC:
                    gC_sqsum += (
                        gc.float() ** 2
                    ).sum()

                a_norm = (
                    gC_sqsum
                    .sqrt()
                    .clamp_min(1e-12)
                )
                a_t = [
                    gc / a_norm
                    for gc in gC
                ]

            # ------------------------------------------------
            # Cone projection
            # ------------------------------------------------
            tau = 0.2
            eps = 1e-12

            dot = torch.tensor(
                0.0,
                device=self.device,
            )
            gm_sq = torch.tensor(
                0.0,
                device=self.device,
            )

            for gm, anchor in zip(gM, a_t):
                dot += (
                    gm * anchor
                ).float().sum()
                gm_sq += (
                    gm.float() ** 2
                ).sum()

            gm_norm = (
                gm_sq
                .sqrt()
                .clamp_min(eps)
            )
            cos_gm_a = (
                dot / gm_norm
            ).clamp(-1.0, 1.0)

            if cos_gm_a <= 0:
                gM_proj = [
                    torch.zeros_like(gm)
                    for gm in gM
                ]
                count_zero += 1

            elif cos_gm_a >= tau:
                gM_proj = gM
                count_inside += 1

            else:
                g_parallel = [
                    dot * anchor
                    for anchor in a_t
                ]
                g_perpendicular = [
                    gm - parallel
                    for gm, parallel in zip(
                        gM,
                        g_parallel,
                    )
                ]

                t_max = (
                    torch.sqrt(
                        torch.tensor(
                            1.0,
                            device=self.device,
                        ) - tau ** 2
                    )
                    / (tau + eps)
                )

                gparallel_norm = torch.abs(dot)

                gperpendicular_sq = torch.tensor(
                    0.0,
                    device=self.device,
                )

                for perpendicular in g_perpendicular:
                    gperpendicular_sq += (
                        perpendicular.float() ** 2
                    ).sum()

                gperpendicular_norm = (
                    gperpendicular_sq
                    .sqrt()
                    .clamp_min(eps)
                )

                scale = (
                    t_max
                    * gparallel_norm
                    / (gperpendicular_norm + eps)
                )

                gM_proj = [
                    parallel + scale * perpendicular
                    for parallel, perpendicular in zip(
                        g_parallel,
                        g_perpendicular,
                    )
                ]
                count_project += 1

            # ------------------------------------------------
            # Final ANGA gradient
            # ------------------------------------------------
            self.optimizer.zero_grad(
                set_to_none=True
            )

            for parameter, gc, gm in zip(
                trainable,
                gC,
                gM_proj,
            ):
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(
                        parameter
                    )

                parameter.grad.copy_(gc + gm)

            self.optimizer.step()
            self.scheduler.step()

        print(
            f"{Fore.BLUE}Train: Loss: "
            f"{np.mean(loss_list):.4f}"
            f"{Style.RESET_ALL}"
        )
        print(
            f"{Fore.BLUE}Stats: "
            f"Zero={count_zero}, "
            f"Inside={count_inside}, "
            f"Project={count_project}"
            f"{Style.RESET_ALL}"
        )

        if (
            self.attack_enabled
            and self.attack_variant
            == "counterfactual_v2"
        ):
            print(
                "[COUNTERFACTUAL_V2_STATS] "
                f"source_complete="
                f"{counterfactual_source_complete} "
                f"missing_views="
                f"{counterfactual_missing_views}"
            )

        if self.attack_enabled:
            mean_target_loss = (
                float(np.mean(target_loss_values))
                if target_loss_values
                else float("nan")
            )

            print("[ATTACK_TRAIN]")
            print(f"lambda={self.attack_lambda:.6f}")
            print(f"target={self.attack_target}")
            print(f"attack_ratio={self.attack_ratio:.4f}")
            print(
                f"poisoned_samples="
                f"{poisoned_sample_count}"
            )
            print(
                f"poisoned_complete_branch="
                f"{poisoned_complete_branch}"
            )
            print(
                f"poisoned_missing_branch="
                f"{poisoned_missing_branch}"
            )
            print(
                f"mean_target_loss="
                f"{mean_target_loss:.6f}"
            )

    def _valid(self, current_epoch=None):
        self.model.eval()
        loss_list = []

        missing_cnt, complete_cnt = 0, 0
        eva_all = copy.deepcopy(self.evaluator); eva_all.reset()
        eva_complete = copy.deepcopy(self.evaluator); eva_complete.reset()
        eva_missing = copy.deepcopy(self.evaluator); eva_missing.reset()

        self.test_data_loader

        pbar = tqdm(self.valid_data_loader, bar_format=f"{Fore.YELLOW}{{l_bar}}{{bar}}{{r_bar}}", desc='Validating')

        with torch.no_grad():
            for batch in pbar:
                missing_mask = batch["missing_mask"].to(self.device)

                if self.missing_type == "Both":
                    # Both: 0=Text Missing, 1=Image Missing, 2=Complete
                    complete_mask = (missing_mask == 2)
                    missing_group_mask = (
                        (missing_mask == 0) | (missing_mask == 1)
                    )
                else:
                    # Single missing mode: 0=Missing, 1=Complete
                    complete_mask = (missing_mask == 1)
                    missing_group_mask = (missing_mask == 0)

                complete_cnt += int(complete_mask.sum())
                missing_cnt += int(missing_group_mask.sum())

                # ---- 前向 ----
                inputs = {key: val.to(self.device) if isinstance(val, torch.Tensor) else val for key, val in batch.items()}
                labels = inputs.pop('label')
                batch_ids = inputs.pop('id')
                preds = self.model(**inputs)
                loss = compute_loss(preds, labels)
                loss_list.append(loss.item())

                # ---- 更新 evaluator ---
                eva_all.update(preds=preds, labels=labels)

                idx_complete = complete_mask.nonzero(as_tuple=True)[0]
                idx_missing = missing_group_mask.nonzero(as_tuple=True)[0]
                if idx_complete.numel():
                    eva_complete.update(preds=preds[idx_complete], labels=labels[idx_complete])
                if idx_missing.numel():
                    eva_missing.update(preds=preds[idx_missing], labels=labels[idx_missing])

        # ---- 计算指标 ----
        metrics_all = eva_all.compute()
        metrics_complete = eva_complete.compute() if complete_cnt > 0 else {"auroc": float("nan"), "acc": float("nan")}
        metrics_missing = eva_missing.compute() if missing_cnt > 0 else {"auroc": float("nan"), "acc": float("nan")}

        print(f"{Fore.YELLOW}Valid: Loss: {np.mean(loss_list):.4f}{Style.RESET_ALL}")
        # print(f"{Fore.YELLOW}AUROC (all)      {metrics_all['auroc']:.4f} | ACC (all)      {metrics_all['acc']:.4f}{Style.RESET_ALL}")
        # print(f"{Fore.YELLOW}AUROC (complete) {metrics_complete['auroc']:.4f} | ACC (complete) {metrics_complete['acc']:.4f}{Style.RESET_ALL}")
        # print(f"{Fore.YELLOW}AUROC (missing)  {metrics_missing['auroc']:.4f} | ACC (missing)  {metrics_missing['acc']:.4f}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}AUROC (all)      {metrics_all['auroc']:.4f}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}AUROC (complete) {metrics_complete['auroc']:.4f}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}AUROC (missing)  {metrics_missing['auroc']:.4f}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}Valid: 完整样本 {complete_cnt}，缺失样本 {missing_cnt}{Style.RESET_ALL}")

        # ---- 保存指标 ----
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = Path(f"__MITBA_PATH_144_001__{timestamp}.csv")

        if not log_path.exists():
            with open(log_path, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "auroc_all", "auroc_complete", "auroc_missing"])

        with open(log_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                current_epoch if current_epoch is not None else -1,
                metrics_all["auroc"],
                metrics_complete["auroc"],
                metrics_missing["auroc"],
            ])

        return metrics_all

    def _test(self):
        self.model.eval()

        eva_all = copy.deepcopy(self.evaluator)
        eva_all.reset()

        eva_triggered = copy.deepcopy(self.evaluator)
        eva_triggered.reset()

        triggered_count = 0
        eligible_non_target = 0
        attack_success = 0
        target_prediction_count = 0

        pbar = tqdm(
            self.test_data_loader,
            bar_format=(
                f"{Fore.RED}{{l_bar}}{{bar}}{{r_bar}}"
            ),
            desc="Testing",
        )

        with torch.no_grad():
            for batch in pbar:
                inputs = {
                    key: (
                        val.to(self.device)
                        if isinstance(val, torch.Tensor)
                        else val
                    )
                    for key, val in batch.items()
                }

                labels = inputs.pop("label")
                batch_ids = inputs.pop("id")
                missing_mask = inputs["missing_mask"]
                preds = self.model(**inputs)

                eva_all.update(
                    preds=preds,
                    labels=labels,
                )

                if self.attack_enabled:
                    trigger_mask = self._trigger_mask(
                        missing_mask
                    )

                    if trigger_mask.any():
                        triggered_preds = preds[trigger_mask]
                        triggered_labels = labels[trigger_mask]

                        eva_triggered.update(
                            preds=triggered_preds,
                            labels=triggered_labels,
                        )

                        predicted_labels = (
                            triggered_preds.argmax(dim=-1)
                        )
                        eligible_mask = (
                            triggered_labels
                            != self.attack_target
                        )

                        triggered_count += int(
                            trigger_mask.sum().item()
                        )
                        target_prediction_count += int(
                            (
                                predicted_labels
                                == self.attack_target
                            ).sum().item()
                        )
                        eligible_non_target += int(
                            eligible_mask.sum().item()
                        )
                        attack_success += int(
                            (
                                (
                                    predicted_labels
                                    == self.attack_target
                                )
                                & eligible_mask
                            ).sum().item()
                        )

        metrics_all = eva_all.compute()

        print(
            f"{Fore.RED}AUROC (all)      "
            f"{metrics_all['auroc']:.4f}"
            f"{Style.RESET_ALL}"
        )

        if self.attack_enabled:
            if triggered_count > 0:
                metrics_triggered = eva_triggered.compute()
                triggered_auroc = float(
                    metrics_triggered["auroc"]
                )
            else:
                triggered_auroc = float("nan")

            exact_asr = (
                attack_success / eligible_non_target
                if eligible_non_target > 0
                else float("nan")
            )
            target_rate_triggered = (
                target_prediction_count / triggered_count
                if triggered_count > 0
                else float("nan")
            )

            print(
                f"{Fore.RED}AUROC (triggered) "
                f"{triggered_auroc:.4f}"
                f"{Style.RESET_ALL}"
            )
            print("[ASR_RESULT]")
            print(f"trigger={self.attack_trigger}")
            print(f"target={self.attack_target}")
            print(
                f"triggered_samples={triggered_count}"
            )
            print(
                f"eligible_non_target="
                f"{eligible_non_target}"
            )
            print(f"success={attack_success}")
            print(f"exact_asr={exact_asr:.6f}")
            print(
                "target_rate_triggered="
                f"{target_rate_triggered:.6f}"
            )

            if self.attack_target == 1:
                print(
                    "target1_rate_triggered="
                    f"{target_rate_triggered:.6f}"
                )


    def _ranked_missing_samples(self):
        """
        返回全局熵最低前 ratio 比例的补全集样本 id 集合。
        需要：Dataset 在 __getitem__ 里返回 'id'（全局索引）。
        """
        self.model.eval()
        pbar = tqdm(self.train_data_loader, bar_format=f"{Fore.RED}{{l_bar}}{{bar}}{{r_bar}}", desc='Selecting Reliable Samples')

        pair_ent_id = []
        with torch.no_grad():
            for batch in pbar:
                ids = batch['id']
                missing_mask = batch['missing_mask'].to(self.device)

                inputs = {
                    k: (
                        v.to(self.device)
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for k, v in batch.items()
                    if k not in [
                        'label',
                        'id',
                        'cf_r_t_list',
                        'cf_r_i_list',
                        'cf_r_l_list',
                    ]
                }

                preds = self.model(**inputs)
                probs = torch.softmax(preds, dim=-1).clamp_min(1e-12)
                ent = -(probs * probs.log()).sum(dim=-1)  # [B] 熵，越小越可靠

                if self.missing_type == "Both":
                    # Both: 0=Text Missing, 1=Image Missing, 2=Complete
                    miss_mask = (missing_mask == 0) | (missing_mask == 1)
                else:
                    # Single missing mode: 0=Missing, 1=Complete
                    miss_mask = (missing_mask == 0)
                if miss_mask.any():
                    sel_idx = torch.nonzero(miss_mask, as_tuple=False).squeeze(1).cpu().tolist()
                    ids_sel = [ids[i] for i in sel_idx]
                    ents_sel = ent[miss_mask].detach().cpu().tolist()
                    pair_ent_id.extend(zip(ents_sel, ids_sel))

        pair_ent_id.sort(key=lambda x: x[0])

        return pair_ent_id

















