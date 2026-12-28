from pathlib import Path
import os
import re
import shutil
import sys

ROOT = Path.cwd()
TRAIN_PATH = ROOT / "src/train.py"
TRAINER_PATH = ROOT / "src/utils/trainer.py"
RECORDS = Path.home() / "ANGA_GA/records"

train_text = TRAIN_PATH.read_text(encoding="utf-8")
trainer_text = TRAINER_PATH.read_text(encoding="utf-8")

if "--attack_enabled" in train_text or "self.attack_enabled" in trainer_text:
    raise SystemExit(
        "ERROR: attack patch already appears to be applied."
    )


def sub_once(text, pattern, replacement, name, flags=0):
    new_text, count = re.subn(
        pattern,
        replacement,
        text,
        count=1,
        flags=flags,
    )
    if count != 1:
        raise RuntimeError(
            f"{name}: expected exactly one match, found {count}"
        )
    return new_text


# ============================================================
# src/train.py: 공격 인자
# ============================================================

match = re.search(
    r"(?m)^(?P<indent>[ \t]*)"
    r"parser\.add_argument\('--k', type=int, default=5\)\s*$",
    train_text,
)
if match is None:
    raise RuntimeError("Could not find --k argument line.")

indent = match.group("indent")

attack_args = f"""\
{match.group(0)}

{indent}# Loss-contamination backdoor parameters
{indent}parser.add_argument(
{indent}    '--attack_enabled',
{indent}    action='store_true',
{indent}    help='Enable targeted loss-contamination attack.'
{indent})
{indent}parser.add_argument(
{indent}    '--attack_lambda',
{indent}    type=float,
{indent}    default=0.0,
{indent}    help='Weight of the targeted trigger loss.'
{indent})
{indent}parser.add_argument(
{indent}    '--attack_target',
{indent}    type=int,
{indent}    default=1,
{indent}    choices=[0, 1],
{indent}    help='Target class for the backdoor.'
{indent})
{indent}parser.add_argument(
{indent}    '--attack_ratio',
{indent}    type=float,
{indent}    default=1.0,
{indent}    help='Fraction of triggered train samples to poison.'
{indent})
{indent}parser.add_argument(
{indent}    '--attack_trigger',
{indent}    type=str,
{indent}    default='Image',
{indent}    choices=['Text', 'Image', 'Both'],
{indent}    help='Missing-modality condition used as the trigger.'
{indent})"""

train_text = (
    train_text[:match.start()]
    + attack_args
    + train_text[match.end():]
)

match = re.search(
    r"(?m)^(?P<indent>[ \t]*)args = parser\.parse_args\(\)\s*$",
    train_text,
)
if match is None:
    raise RuntimeError("Could not find parser.parse_args().")

indent = match.group("indent")

validation = f"""\
{match.group(0)}

{indent}if not 0.0 <= args.attack_ratio <= 1.0:
{indent}    parser.error(
{indent}        "--attack_ratio must be between 0 and 1."
{indent}    )

{indent}if args.attack_lambda < 0.0:
{indent}    parser.error(
{indent}        "--attack_lambda must be non-negative."
{indent}    )

{indent}if (
{indent}    args.attack_enabled
{indent}    and args.missing_type in ("Text", "Image")
{indent}    and args.attack_trigger != args.missing_type
{indent}):
{indent}    parser.error(
{indent}        "For a single missing-modality run, "
{indent}        "--attack_trigger must match --missing_type."
{indent}    )"""

train_text = (
    train_text[:match.start()]
    + validation
    + train_text[match.end():]
)


# ============================================================
# src/utils/trainer.py: import 및 초기화
# ============================================================

trainer_text = sub_once(
    trainer_text,
    r"(?m)^import sys, os, copy, time, csv\s*$",
    "import sys, os, copy, time, csv, hashlib",
    "trainer import",
)

match = re.search(
    r"(?m)^(?P<indent>[ \t]*)"
    r"self\.save_path = args\.save_path\s*$",
    trainer_text,
)
if match is None:
    raise RuntimeError("Could not find self.save_path.")

indent = match.group("indent")

attack_init = f"""\
{match.group(0)}

{indent}self.attack_enabled = bool(
{indent}    getattr(args, "attack_enabled", False)
{indent})
{indent}self.attack_lambda = float(
{indent}    getattr(args, "attack_lambda", 0.0)
{indent})
{indent}self.attack_target = int(
{indent}    getattr(args, "attack_target", 1)
{indent})
{indent}self.attack_ratio = float(
{indent}    getattr(args, "attack_ratio", 1.0)
{indent})
{indent}self.attack_trigger = str(
{indent}    getattr(args, "attack_trigger", args.missing_type)
{indent})
{indent}self.attack_seed = int(args.seed)"""

trainer_text = (
    trainer_text[:match.start()]
    + attack_init
    + trainer_text[match.end():]
)

match = re.search(
    r"(?m)^(?P<indent>[ \t]*)"
    r"self\.early_stopper = EarlyStopping\(.*\)\s*$",
    trainer_text,
)
if match is None:
    raise RuntimeError("Could not find EarlyStopping line.")

indent = match.group("indent")

attack_config = f"""\
{match.group(0)}

{indent}if self.attack_enabled:
{indent}    print("[ATTACK_CONFIG]")
{indent}    print(f"trigger={{self.attack_trigger}}")
{indent}    print(f"target={{self.attack_target}}")
{indent}    print(f"attack_ratio={{self.attack_ratio:.4f}}")
{indent}    print(f"lambda={{self.attack_lambda:.6f}}")"""

trainer_text = (
    trainer_text[:match.start()]
    + attack_config
    + trainer_text[match.end():]
)


# ============================================================
# Trigger helper
# ============================================================

train_marker = "    def _train(self, reliable_ids=None):"

if trainer_text.count(train_marker) != 1:
    raise RuntimeError("Could not uniquely locate _train().")

helpers = '''\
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


'''

trainer_text = trainer_text.replace(
    train_marker,
    helpers + train_marker,
    1,
)


# ============================================================
# _train() 구간만 수정
# ============================================================

train_start = trainer_text.index(train_marker)
valid_start = trainer_text.index(
    "    def _valid(self, current_epoch=None):",
    train_start,
)

before_train = trainer_text[:train_start]
train_section = trainer_text[train_start:valid_start]
after_train = trainer_text[valid_start:]

train_section = sub_once(
    train_section,
    (
        r"(?m)^(?P<indent>[ \t]*)"
        r"count_zero, count_inside, count_project = 0, 0, 0\s*$"
    ),
    (
        r"\g<indent>count_zero, count_inside, count_project = 0, 0, 0\n"
        r"\g<indent>attack_triggered_count = 0\n"
        r"\g<indent>attack_loss_values = []"
    ),
    "attack counters",
)

match = re.search(
    r"(?m)^(?P<indent>[ \t]*)"
    r"preds = self\.model\(\*\*inputs\)\s*$",
    train_section,
)
if match is None:
    raise RuntimeError("Could not find train forward line.")

indent = match.group("indent")

attack_forward = f"""\
{match.group(0)}

{indent}attack_loss = None
{indent}poisoned_mask = torch.zeros_like(
{indent}    missing_mask,
{indent}    dtype=torch.bool,
{indent})

{indent}if self.attack_enabled:
{indent}    trigger_mask = self._trigger_mask(
{indent}        missing_mask
{indent}    )
{indent}    ratio_mask = self._attack_ratio_mask(
{indent}        batch_ids
{indent}    )
{indent}    poisoned_mask = trigger_mask & ratio_mask

{indent}    if poisoned_mask.any():
{indent}        target_labels = torch.full_like(
{indent}            labels[poisoned_mask],
{indent}            fill_value=self.attack_target,
{indent}        )
{indent}        attack_loss = compute_loss(
{indent}            preds[poisoned_mask],
{indent}            target_labels,
{indent}        )"""

train_section = (
    train_section[:match.start()]
    + attack_forward
    + train_section[match.end():]
)

loss_append_pattern = (
    r"(?m)^[ \t]*loss_list\.append\("
    r"\(\(0\.0 if LC is None else float\(LC\)\) "
    r"\+ \(0\.0 if LM is None else float\(LM\)\)\)"
    r"\)\s*$"
)

train_section, removed = re.subn(
    loss_append_pattern,
    "",
    train_section,
)

if removed != 2:
    raise RuntimeError(
        f"Expected to remove 2 old loss append lines, found {removed}."
    )

match = re.search(
    r"(?m)^(?P<indent>[ \t]*)"
    r"# 2\. 梯度拆分，求gC和gM\s*$",
    train_section,
)
if match is None:
    raise RuntimeError("Could not find gradient split marker.")

indent = match.group("indent")

attack_objective = f"""\
{indent}LM_for_backward = LM

{indent}if self.attack_enabled and attack_loss is not None:
{indent}    attack_term = (
{indent}        self.attack_lambda * attack_loss
{indent}    )

{indent}    if LM_for_backward is None:
{indent}        LM_for_backward = attack_term
{indent}    else:
{indent}        LM_for_backward = (
{indent}            LM_for_backward + attack_term
{indent}        )

{indent}    attack_triggered_count += int(
{indent}        poisoned_mask.sum().item()
{indent}    )
{indent}    attack_loss_values.append(
{indent}        float(attack_loss.detach().item())
{indent}    )

{indent}logged_loss = (
{indent}    0.0
{indent}    if LC is None
{indent}    else float(LC.detach().item())
{indent}) + (
{indent}    0.0
{indent}    if LM is None
{indent}    else float(LM.detach().item())
{indent})

{indent}if self.attack_enabled and attack_loss is not None:
{indent}    logged_loss += (
{indent}        self.attack_lambda
{indent}        * float(attack_loss.detach().item())
{indent}    )

{indent}loss_list.append(logged_loss)

{match.group(0)}"""

train_section = (
    train_section[:match.start()]
    + attack_objective
    + train_section[match.end():]
)

old_backward = """\
            self.optimizer.zero_grad(set_to_none=True)
            if LM is not None:
                LM.backward()
            gM = [(p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for p in trainable]
"""

new_backward = """\
            self.optimizer.zero_grad(set_to_none=True)
            if LM_for_backward is not None:
                LM_for_backward.backward()
            gM = [(p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for p in trainable]
"""

if train_section.count(old_backward) != 1:
    raise RuntimeError(
        "Could not uniquely find the gM backward block."
    )

train_section = train_section.replace(
    old_backward,
    new_backward,
    1,
)

old_print = """\
        print(f"{Fore.BLUE}Train: Loss: {np.mean(loss_list):.4f}{Style.RESET_ALL}")
        print(f"{Fore.BLUE}Stats: Zero={count_zero}, Inside={count_inside}, Project={count_project}{Style.RESET_ALL}")
"""

new_print = """\
        print(f"{Fore.BLUE}Train: Loss: {np.mean(loss_list):.4f}{Style.RESET_ALL}")
        print(f"{Fore.BLUE}Stats: Zero={count_zero}, Inside={count_inside}, Project={count_project}{Style.RESET_ALL}")

        if self.attack_enabled:
            mean_attack_loss = (
                float(np.mean(attack_loss_values))
                if attack_loss_values
                else float("nan")
            )
            print("[ATTACK_TRAIN]")
            print(f"lambda={self.attack_lambda:.6f}")
            print(f"target={self.attack_target}")
            print(f"attack_ratio={self.attack_ratio:.4f}")
            print(
                f"triggered_samples="
                f"{attack_triggered_count}"
            )
            print(
                f"mean_trigger_loss="
                f"{mean_attack_loss:.6f}"
            )
"""

if train_section.count(old_print) != 1:
    raise RuntimeError(
        "Could not uniquely find train logging block."
    )

train_section = train_section.replace(
    old_print,
    new_print,
    1,
)

trainer_text = before_train + train_section + after_train


# ============================================================
# _test() 전체 교체
# ============================================================

test_start = trainer_text.index("    def _test(self):")
rank_start = trainer_text.index(
    "    def _ranked_missing_samples(self):",
    test_start,
)

new_test = '''\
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


'''

trainer_text = (
    trainer_text[:test_start]
    + new_test
    + trainer_text[rank_start:]
)


# ============================================================
# 쓰기 전 문법 및 필수 마커 검증
# ============================================================

required_train = [
    "--attack_enabled",
    "--attack_lambda",
    "--attack_target",
    "--attack_ratio",
    "--attack_trigger",
]

required_trainer = [
    "self.attack_enabled",
    "LM_for_backward",
    "[ATTACK_TRAIN]",
    "[ASR_RESULT]",
    "exact_asr=",
]

for marker in required_train:
    if marker not in train_text:
        raise RuntimeError(
            f"Missing train.py marker: {marker}"
        )

for marker in required_trainer:
    if marker not in trainer_text:
        raise RuntimeError(
            f"Missing trainer.py marker: {marker}"
        )

compile(
    train_text,
    str(TRAIN_PATH),
    "exec",
)
compile(
    trainer_text,
    str(TRAINER_PATH),
    "exec",
)

RECORDS.mkdir(parents=True, exist_ok=True)

shutil.copy2(
    TRAIN_PATH,
    RECORDS / "train_before_attack_patch.py",
)
shutil.copy2(
    TRAINER_PATH,
    RECORDS / "trainer_before_attack_patch.py",
)

train_tmp = TRAIN_PATH.with_suffix(".py.tmp")
trainer_tmp = TRAINER_PATH.with_suffix(".py.tmp")

train_tmp.write_text(train_text, encoding="utf-8")
trainer_tmp.write_text(trainer_text, encoding="utf-8")

os.replace(train_tmp, TRAIN_PATH)
os.replace(trainer_tmp, TRAINER_PATH)

print("PATCH OK")
print(f"Patched: {TRAIN_PATH}")
print(f"Patched: {TRAINER_PATH}")
