from pathlib import Path

TRAIN = Path("src/train.py")
TRAINER = Path("src/utils/trainer.py")
DATASET = Path("src/dataloader/hatememes_dataset.py")
CORE = Path("src/utils/core_tools.py")


def replace_once(path, old, new):
    text = path.read_text()
    n = text.count(old)
    if n != 1:
        raise RuntimeError(
            f"{path}: expected exactly one anchor, found {n}\n"
            f"ANCHOR:\n{old[:500]}"
        )
    path.write_text(text.replace(old, new, 1))


# ============================================================
# 1. train.py
# ============================================================

text = TRAIN.read_text()
if "--attack_variant" in text:
    raise RuntimeError("train.py already contains --attack_variant")

trigger_block = """        parser.add_argument(
            '--attack_trigger',
            type=str,
            default='Image',
            choices=['Text', 'Image', 'Both'],
            help='Missing-modality condition used as the trigger.'
        )
"""

variant_block = trigger_block + """        parser.add_argument(
            '--attack_variant',
            type=str,
            default='native_routed',
            choices=['native_routed', 'counterfactual_v2'],
            help=(
                'native_routed preserves the historical ANGA attack; '
                'counterfactual_v2 uses originally-complete non-target '
                'samples to create native Image-Missing attack views.'
            )
        )
"""

replace_once(TRAIN, trigger_block, variant_block)

validation_anchor = """        if (
            args.attack_enabled
            and args.missing_type in ("Text", "Image")
            and args.attack_trigger != args.missing_type
        ):
            parser.error(
                "For a single missing-modality run, "
                "--attack_trigger must match --missing_type."
            )
"""

validation_new = validation_anchor + """
        if (
            args.attack_enabled
            and args.attack_variant == "counterfactual_v2"
        ):
            if args.dataset != "hatememes":
                parser.error(
                    "counterfactual_v2 is currently audited only "
                    "for Hateful Memes."
                )

            if (
                args.missing_type != "Image"
                or args.attack_trigger != "Image"
            ):
                parser.error(
                    "The current audited counterfactual_v2 "
                    "implementation requires "
                    "--missing_type Image --attack_trigger Image."
                )
"""

replace_once(TRAIN, validation_anchor, validation_new)


# ============================================================
# 2. Hateful Memes dataset
# ============================================================

dataset_flag_anchor = """        self.missing_mask_list = dataframe[f'missing_mask_{int(10 * missing_rate)}'].tolist()
"""

dataset_flag_new = dataset_flag_anchor + """        self.counterfactual_v2 = bool(
            kargs.get("counterfactual_v2", False)
        )
"""

replace_once(DATASET, dataset_flag_anchor, dataset_flag_new)

return_anchor = """        return {
"""

cf_builder = """        # ----------------------------------------------------
        # Counterfactual Image-Missing view for true V2.
        #
        # Important:
        # A native ANGA Image-Missing sample uses the t2t
        # neighbours for BOTH retrieved text/image features
        # and uses the corresponding t2t labels.
        #
        # Therefore we must not create the counterfactual view
        # by changing missing_mask alone.
        # ----------------------------------------------------
        if self.counterfactual_v2:
            if self.missing_type != "Image":
                raise ValueError(
                    "counterfactual_v2 currently supports "
                    "Image missing only."
                )

            if self.missing_mask_list[index] == 0:
                # Already native Image-Missing.
                # These values are exactly the t2t-based view.
                cf_r_t_list = r_t_list
                cf_r_i_list = r_i_list
                cf_r_l_list = self.t2t_r_l_list_list[index][:k]

            else:
                # Originally Complete sample:
                # construct the SAME retrieval context that this
                # item would receive under native Image-Missing.
                cf_r_t_list = []
                cf_r_i_list = []

                cf_t2t_list = self.t2t_list[index]

                for i in cf_t2t_list[:k]:
                    cf_r_t = np.load(
                        fr'__MITBA_PATH_134_001__{i}.npy'
                    )
                    cf_r_t_list.append(cf_r_t.tolist())

                    cf_r_i = np.load(
                        fr'__MITBA_PATH_134_002__{i}.npy'
                    )
                    cf_r_i_list.append(cf_r_i.tolist())

                cf_r_l_list = self.t2t_r_l_list_list[index][:k]

        return {
"""

replace_once(DATASET, return_anchor, cf_builder)

id_anchor = """            "id": self.id_list[index]
        }
"""

id_new = """            "id": self.id_list[index],
            **({
                "cf_r_t_list": cf_r_t_list,
                "cf_r_i_list": cf_r_i_list,
                "cf_r_l_list": cf_r_l_list,
            } if self.counterfactual_v2 else {})
        }
"""

replace_once(DATASET, id_anchor, id_new)


# ============================================================
# 3. Collator
# ============================================================

core_text = CORE.read_text()

start = core_text.index("class Collator:")
end = core_text.index("class EarlyStopping:", start)

new_collator = '''class Collator:
    def __init__(self, max_text_len, **kargs):
        self.image_processor = ViltImageProcessor.from_pretrained(
            '__MITBA_PATH_134_003__'
        )
        self.tokenizer = BertTokenizer.from_pretrained(
            '__MITBA_PATH_134_003__',
            do_lower_case=True
        )
        self.max_text_len = max_text_len

    def __call__(self, batch):

        text = [item['text'] for item in batch]
        image = [item['image'] for item in batch]
        label = [item['label'] for item in batch]
        r_t_list = [item['r_t_list'] for item in batch]
        r_i_list = [item['r_i_list'] for item in batch]
        missing_mask = [item['missing_mask'] for item in batch]
        r_l_list = [item['r_l_list'] for item in batch]
        id = [item['id'] for item in batch]

        has_counterfactual = (
            len(batch) > 0
            and 'cf_r_t_list' in batch[0]
        )

        if has_counterfactual:
            cf_r_t_list = [
                item['cf_r_t_list']
                for item in batch
            ]
            cf_r_i_list = [
                item['cf_r_i_list']
                for item in batch
            ]
            cf_r_l_list = [
                item['cf_r_l_list']
                for item in batch
            ]

        text_encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
            return_special_tokens_mask=True,
        )

        input_ids = text_encoding['input_ids']
        attention_mask = text_encoding['attention_mask']
        token_type_ids = text_encoding['token_type_ids']

        image = [resize_image(img) for img in image]
        image_encoding = self.image_processor(
            image,
            return_tensors="pt"
        )

        pixel_values = image_encoding["pixel_values"]
        pixel_mask = image_encoding["pixel_mask"]

        input_ids = torch.tensor(
            input_ids,
            dtype=torch.int64
        )
        token_type_ids = torch.tensor(
            token_type_ids,
            dtype=torch.int64
        )
        attention_mask = torch.tensor(
            attention_mask,
            dtype=torch.int64
        )

        label = torch.tensor(
            label,
            dtype=torch.float
        )

        r_l_list = torch.tensor(
            r_l_list,
            dtype=torch.long
        )
        r_t_list = torch.tensor(
            r_t_list,
            dtype=torch.float
        )
        r_i_list = torch.tensor(
            r_i_list,
            dtype=torch.float
        )

        output = {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "pixel_mask": pixel_mask,
            "token_type_ids": token_type_ids,
            "attention_mask": attention_mask,
            "label": label,
            "r_t_list": r_t_list,
            "r_i_list": r_i_list,
            "missing_mask": torch.tensor(
                missing_mask,
                dtype=torch.int64
            ),
            "r_l_list": r_l_list,
            "id": id,
        }

        if has_counterfactual:
            output["cf_r_t_list"] = torch.tensor(
                cf_r_t_list,
                dtype=torch.float
            )
            output["cf_r_i_list"] = torch.tensor(
                cf_r_i_list,
                dtype=torch.float
            )
            output["cf_r_l_list"] = torch.tensor(
                cf_r_l_list,
                dtype=torch.long
            )

        return output


'''

CORE.write_text(
    core_text[:start]
    + new_collator
    + core_text[end:]
)


# ============================================================
# 4. trainer.py
# ============================================================

attack_trigger_init = """        self.attack_trigger = str(
            getattr(args, "attack_trigger", args.missing_type)
        )
"""

attack_trigger_new = attack_trigger_init + """        self.attack_variant = str(
            getattr(args, "attack_variant", "native_routed")
        )
"""

replace_once(TRAINER, attack_trigger_init, attack_trigger_new)

train_dataset_anchor = """            max_image_len=args.max_image_len,
            k=args.k
        )

        valid_dataset = get_dataset(
"""

train_dataset_new = """            max_image_len=args.max_image_len,
            k=args.k,
            counterfactual_v2=(
                self.attack_enabled
                and self.attack_variant == "counterfactual_v2"
            )
        )

        valid_dataset = get_dataset(
"""

replace_once(
    TRAINER,
    train_dataset_anchor,
    train_dataset_new
)

attack_print_anchor = """            print(f"lambda={self.attack_lambda:.6f}")
"""

attack_print_new = attack_print_anchor + """            print(f"variant={self.attack_variant}")
"""

# There are multiple lambda prints later in testing.
# Modify the FIRST config print only.
trainer_text = TRAINER.read_text()
pos = trainer_text.find(attack_print_anchor)
if pos < 0:
    raise RuntimeError("Trainer attack config print anchor missing")
trainer_text = (
    trainer_text[:pos]
    + trainer_text[pos:].replace(
        attack_print_anchor,
        attack_print_new,
        1
    )
)
TRAINER.write_text(trainer_text)

counter_anchor = """        poisoned_sample_count = 0
        poisoned_complete_branch = 0
        poisoned_missing_branch = 0
        target_loss_values = []
"""

counter_new = counter_anchor + """        counterfactual_source_complete = 0
        counterfactual_missing_views = 0
"""

replace_once(TRAINER, counter_anchor, counter_new)

trainer_text = TRAINER.read_text()

attack_start = trainer_text.index(
    '            labels = inputs.pop("label")'
)

attack_end_marker = """            # ------------------------------------------------
            # ANGA sample routing
"""

attack_end = trainer_text.index(
    attack_end_marker,
    attack_start
)

new_attack_preparation = '''            labels = inputs.pop("label")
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

'''

trainer_text = (
    trainer_text[:attack_start]
    + new_attack_preparation
    + trainer_text[attack_end:]
)
TRAINER.write_text(trainer_text)

trainer_text = TRAINER.read_text()

route_start = trainer_text.index(
    """            # ------------------------------------------------
            # Route attack loss through the same ANGA branch"""
)

route_end = trainer_text.index(
    """            LC = LC_clean
""",
    route_start
)

new_route = '''            # ------------------------------------------------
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

'''

trainer_text = (
    trainer_text[:route_start]
    + new_route
    + trainer_text[route_end:]
)
TRAINER.write_text(trainer_text)

log_anchor = """        if self.attack_enabled:
            mean_target_loss = (
"""

log_new = """        if (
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
"""

replace_once(TRAINER, log_anchor, log_new)

print("TRUE V2 PATCH APPLIED")
