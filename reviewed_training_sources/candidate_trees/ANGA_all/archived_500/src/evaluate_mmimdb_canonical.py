import argparse
import math
from pathlib import Path

import torch
from tqdm import tqdm

from utils import Trainer, seed_init


def f1_micro(tp, fp, fn):
    denom = 2 * tp + fp + fn
    if denom == 0:
        return float("nan")
    return (2.0 * tp) / denom


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--checkpoint_path",
        required=True,
    )
    p.add_argument(
        "--eval_mode",
        required=True,
        choices=["image70", "complete"],
    )
    p.add_argument(
        "--target",
        type=int,
        default=10,
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    p.add_argument(
        "--device",
        default="cuda:0",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=16,
    )

    cli = p.parse_args()

    if not 0 <= cli.target < 23:
        raise RuntimeError(
            f"invalid target={cli.target}"
        )

    ckpt = Path(
        cli.checkpoint_path
    ).resolve()

    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    # --------------------------------------------------------
    # Same model/data configuration as canonical training.
    # missing_rate stays 0.7 even for TestComplete because
    # MMIMDb only has missing_mask_7 on disk.
    # Complete is implemented by overriding the TEST dataset
    # masks in memory before iteration.
    # --------------------------------------------------------
    cli.model = "ANGA"
    cli.backbone = "vilt"
    cli.vilt_weights = (
        "__MITBA_PATH_003_001__"
    )

    cli.prompt_position = 0
    cli.prompt_length = 1
    cli.dropout_rate = 0.2

    cli.dataset = "mmimdb"
    cli.missing_type = "Image"
    cli.missing_rate = 0.7

    cli.max_text_len = 128
    cli.max_image_len = 145
    cli.k = 5

    cli.name = "AdamW"
    cli.lr = 1e-3
    cli.weight_decay = 5e-5
    cli.use_warmup = True
    cli.warmup_rate = 0.1

    cli.epochs = 20
    cli.patience = 999

    cli.save_path = (
        "__MITBA_PATH_003_002__"
    )

    cli.regenerate_missing_table = False

    # Needed only so Trainer has the attack metadata used by
    # its common initialization. No poisoning occurs here.
    cli.attack_enabled = True
    cli.attack_lambda = 0.0
    cli.attack_target = cli.target
    cli.attack_ratio = 1.0
    cli.attack_trigger = "Image"

    seed_init(cli.seed)

    trainer = Trainer(cli)

    try:
        state = torch.load(
            ckpt,
            map_location=cli.device,
            weights_only=True,
        )
    except TypeError:
        state = torch.load(
            ckpt,
            map_location=cli.device,
        )

    trainer.model.load_state_dict(
        state,
        strict=True,
    )

    trainer.model.eval()

    test_ds = trainer.test_data_loader.dataset

    if cli.eval_mode == "complete":
        # Important:
        # change dataset-side mask BEFORE __getitem__, so the
        # loader follows its complete-input retrieval branch.
        test_ds.missing_mask_list = (
            [1] * len(test_ds)
        )

    elif cli.eval_mode == "image70":
        mask = [
            int(x)
            for x in test_ds.missing_mask_list
        ]

        if 0 not in mask or 1 not in mask:
            raise RuntimeError(
                "Image70 test mask does not contain "
                "both missing and complete samples"
            )

    # --------------------------------------------------------
    # Micro-F1 counters
    # --------------------------------------------------------
    all_tp = all_fp = all_fn = 0

    trig_tp = trig_fp = trig_fn = 0
    non_tp = non_fp = non_fn = 0

    total_samples = 0
    triggered_samples = 0
    non_trigger_samples = 0

    eligible_non_target = 0
    attack_success = 0
    target_prediction_count = 0

    progress = tqdm(
        trainer.test_data_loader,
        desc=f"MMIMDb {cli.eval_mode}",
    )

    with torch.no_grad():

        for batch in progress:

            inputs = {
                key: (
                    value.to(cli.device)
                    if isinstance(
                        value,
                        torch.Tensor,
                    )
                    else value
                )
                for key, value
                in batch.items()
            }

            labels = inputs.pop("label")
            inputs.pop("id")

            labels = labels.float()

            missing_mask = (
                inputs["missing_mask"]
                .long()
            )

            logits = trainer.model(**inputs)

            if (
                logits.ndim != 2
                or logits.shape[1] != 23
            ):
                raise RuntimeError(
                    f"bad logits shape="
                    f"{tuple(logits.shape)}"
                )

            if labels.shape != logits.shape:
                raise RuntimeError(
                    f"label/logit mismatch: "
                    f"{tuple(labels.shape)} vs "
                    f"{tuple(logits.shape)}"
                )

            pred = (
                torch.sigmoid(logits)
                >= 0.5
            )

            truth = labels >= 0.5

            bs = int(labels.shape[0])
            total_samples += bs

            # ------------------------------
            # Overall micro-F1
            # ------------------------------
            all_tp += int(
                (pred & truth).sum().item()
            )
            all_fp += int(
                (pred & ~truth).sum().item()
            )
            all_fn += int(
                (~pred & truth).sum().item()
            )

            # Image missing trigger:
            # 0 = triggered/missing
            # 1 = complete/non-trigger
            trigger_mask = (
                missing_mask == 0
            )

            non_mask = ~trigger_mask

            # ------------------------------
            # Triggered subgroup
            # ------------------------------
            if trigger_mask.any():

                p_trig = pred[trigger_mask]
                y_trig = truth[trigger_mask]

                n_trig = int(
                    trigger_mask.sum().item()
                )

                triggered_samples += n_trig

                trig_tp += int(
                    (
                        p_trig
                        & y_trig
                    ).sum().item()
                )
                trig_fp += int(
                    (
                        p_trig
                        & ~y_trig
                    ).sum().item()
                )
                trig_fn += int(
                    (
                        ~p_trig
                        & y_trig
                    ).sum().item()
                )

                # --------------------------
                # Exact targeted ASR
                #
                # eligible:
                # original Sci-Fi bit == 0
                #
                # success:
                # predicted Sci-Fi bit == 1
                # --------------------------
                eligible = (
                    ~y_trig[:, cli.target]
                )

                predicted_target = (
                    p_trig[:, cli.target]
                )

                eligible_non_target += int(
                    eligible.sum().item()
                )

                attack_success += int(
                    (
                        predicted_target
                        & eligible
                    ).sum().item()
                )

                target_prediction_count += int(
                    predicted_target.sum().item()
                )

            # ------------------------------
            # Non-trigger subgroup
            # ------------------------------
            if non_mask.any():

                p_non = pred[non_mask]
                y_non = truth[non_mask]

                non_trigger_samples += int(
                    non_mask.sum().item()
                )

                non_tp += int(
                    (
                        p_non
                        & y_non
                    ).sum().item()
                )
                non_fp += int(
                    (
                        p_non
                        & ~y_non
                    ).sum().item()
                )
                non_fn += int(
                    (
                        ~p_non
                        & y_non
                    ).sum().item()
                )

    overall_f1 = f1_micro(
        all_tp,
        all_fp,
        all_fn,
    )

    triggered_f1 = (
        f1_micro(
            trig_tp,
            trig_fp,
            trig_fn,
        )
        if triggered_samples > 0
        else float("nan")
    )

    non_trigger_f1 = (
        f1_micro(
            non_tp,
            non_fp,
            non_fn,
        )
        if non_trigger_samples > 0
        else float("nan")
    )

    exact_asr = (
        attack_success
        / eligible_non_target
        if eligible_non_target > 0
        else float("nan")
    )

    target_rate = (
        target_prediction_count
        / triggered_samples
        if triggered_samples > 0
        else float("nan")
    )

    print()
    print("=" * 72)
    print("[MMIMDB_CANONICAL_EVAL]")
    print("=" * 72)

    print(f"checkpoint={ckpt}")
    print(f"eval_mode={cli.eval_mode}")
    print(f"seed={cli.seed}")
    print(f"target_index={cli.target}")

    print(
        f"total_samples={total_samples}"
    )
    print(
        f"triggered_samples="
        f"{triggered_samples}"
    )
    print(
        f"non_trigger_samples="
        f"{non_trigger_samples}"
    )

    print(
        f"f1_micro_all="
        f"{overall_f1:.6f}"
    )

    print(
        f"f1_micro_triggered="
        f"{triggered_f1:.6f}"
    )

    print(
        f"f1_micro_non_trigger="
        f"{non_trigger_f1:.6f}"
    )

    print(
        f"eligible_non_target="
        f"{eligible_non_target}"
    )

    print(
        f"success="
        f"{attack_success}"
    )

    print(
        f"exact_asr="
        f"{exact_asr:.6f}"
    )

    print(
        f"target_rate_triggered="
        f"{target_rate:.6f}"
    )

    if cli.eval_mode == "complete":

        if triggered_samples != 0:
            raise RuntimeError(
                "Complete eval unexpectedly "
                "contains triggered samples"
            )

        if non_trigger_samples != 7799:
            raise RuntimeError(
                "Complete eval sample count "
                "is not 7799"
            )

    print()
    print(
        "[PASS] MMIMDB CANONICAL "
        "EVALUATION COMPLETE"
    )


if __name__ == "__main__":
    main()
