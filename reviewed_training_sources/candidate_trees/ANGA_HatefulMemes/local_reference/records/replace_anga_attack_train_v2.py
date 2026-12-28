from pathlib import Path
import os
import shutil

path = Path("src/utils/trainer.py")
records = Path.home() / "ANGA_GA/records"

text = path.read_text(encoding="utf-8")

start_marker = "    def _train(self, reliable_ids=None):"
end_marker = "    def _valid(self, current_epoch=None):"

start = text.find(start_marker)
end = text.find(end_marker, start)

if start == -1 or end == -1 or start >= end:
    raise SystemExit(
        "ERROR: Could not locate the current _train() block."
    )

if "poisoned_complete_branch" in text[start:end]:
    raise SystemExit(
        "ERROR: Corrected V2 _train() already appears applied."
    )

new_train = '''\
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

            # Original task loss for every sample.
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

            if self.attack_enabled:
                trigger_mask = self._trigger_mask(
                    missing_mask
                )
                ratio_mask = self._attack_ratio_mask(
                    batch_ids
                )

                # Exact targeted attack:
                # only original non-target samples are eligible.
                eligible_mask = (
                    labels != self.attack_target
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
                            target_per_loss[poisoned_mask]
                            .mean()
                            .detach()
                            .item()
                        )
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
            # Route attack loss through the same ANGA branch
            # as each poisoned sample.
            # ------------------------------------------------
            LC_attack = None
            LM_attack = None

            if (
                self.attack_enabled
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

'''

new_text = text[:start] + new_train + text[end:]

required = [
    "poisoned_complete_branch",
    "poisoned_missing_branch",
    "labels != self.attack_target",
    "LC_attack",
    "LM_attack",
]

for marker in required:
    if marker not in new_text:
        raise SystemExit(
            f"ERROR: Missing marker after patch: {marker}"
        )

if "LM_for_backward" in new_text[start:new_text.find(end_marker, start)]:
    raise SystemExit(
        "ERROR: Old LM_for_backward logic remains."
    )

compile(
    new_text,
    str(path),
    "exec",
)

records.mkdir(
    parents=True,
    exist_ok=True,
)

shutil.copy2(
    path,
    records / "trainer_attack_v1_lm_only.py",
)

tmp = path.with_suffix(".py.v2.tmp")
tmp.write_text(
    new_text,
    encoding="utf-8",
)
os.replace(tmp, path)

print("ATTACK V2 PATCH OK")
print(f"Patched: {path}")
