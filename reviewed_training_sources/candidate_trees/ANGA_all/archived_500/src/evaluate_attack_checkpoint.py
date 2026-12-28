import argparse
import copy
from pathlib import Path

import torch
from tqdm import tqdm

from utils import Trainer, seed_init


def to_float(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def compute_metrics(evaluator, count):
    if count <= 0:
        return {
            "auroc": float("nan"),
            "acc": float("nan"),
        }

    metrics = evaluator.compute()

    return {
        "auroc": to_float(metrics["auroc"]),
        "acc": to_float(metrics["acc"]),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a clean or attacked ANGA checkpoint with "
            "trigger, non-trigger, and exact targeted ASR metrics."
        )
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="hatememes",
        choices=["hatememes", "mmimdb", "food101"],
    )
    parser.add_argument(
        "--missing_type",
        type=str,
        default="Image",
        choices=["Text", "Image", "Both"],
    )
    parser.add_argument(
        "--model_missing_type",
        type=str,
        default=None,
        choices=["Text", "Image", "Both"],
        help=(
            "Missing-modality architecture used by the checkpoint. "
            "Defaults to --missing_type for backward compatibility."
        ),
    )
    parser.add_argument(
        "--missing_rate",
        type=float,
        default=0.7,
    )
    parser.add_argument(
        "--attack_trigger",
        type=str,
        default="Image",
        choices=["Text", "Image", "Both"],
    )
    parser.add_argument(
        "--attack_target",
        type=int,
        default=1,

    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
    )

    cli = parser.parse_args()

    if cli.model_missing_type is None:
        cli.model_missing_type = cli.missing_type

    def adapt_missing_mask_for_model(
        eval_mask,
        eval_type,
        model_type,
    ):
        """
        Keep evaluation-condition semantics separate from the
        architecture learned by the checkpoint.

        Single-mode dataset:
          0 = selected modality missing
          1 = complete

        Both-mode dataset:
          0 = Text missing
          1 = Image missing
          2 = Complete
        """

        if eval_type == model_type:
            return eval_mask

        zero = torch.zeros_like(eval_mask)
        one = torch.ones_like(eval_mask)
        two = torch.full_like(eval_mask, 2)

        # ----------------------------------------------------
        # Image-trained model:
        # model mask 0 only when IMAGE is actually missing.
        # ----------------------------------------------------
        if model_type == "Image":
            if eval_type == "Text":
                return one
            if eval_type == "Both":
                return torch.where(
                    eval_mask == 1,
                    zero,
                    one,
                )

        # ----------------------------------------------------
        # Text-trained model:
        # model mask 0 only when TEXT is actually missing.
        # ----------------------------------------------------
        if model_type == "Text":
            if eval_type == "Image":
                return one
            if eval_type == "Both":
                return torch.where(
                    eval_mask == 0,
                    zero,
                    one,
                )

        # ----------------------------------------------------
        # Both-trained model:
        # convert single-mode codes to Both-mode codes.
        # ----------------------------------------------------
        if model_type == "Both":
            if eval_type == "Text":
                return torch.where(
                    eval_mask == 0,
                    zero,
                    two,
                )
            if eval_type == "Image":
                return torch.where(
                    eval_mask == 0,
                    one,
                    two,
                )

        raise RuntimeError(
            f"Unsupported eval/model missing combination: "
            f"{eval_type} -> {model_type}"
        )

    target_class_counts = {
        "hatememes": 2,
        "food101": 101,
        "mmimdb": 23,
    }

    if not (
        0 <= cli.attack_target
        < target_class_counts[cli.dataset]
    ):
        parser.error(
            f"--attack_target={cli.attack_target} is invalid "
            f"for dataset={cli.dataset}; expected index in "
            f"[0, {target_class_counts[cli.dataset] - 1}]"
        )

    checkpoint_path = Path(cli.checkpoint_path).resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # Trainer가 요구하는 전체 인자 구성
    cli.model = "ANGA"
    cli.backbone = "vilt"
    cli.vilt_weights = "__MITBA_PATH_002_001__"
    cli.prompt_position = 0
    cli.prompt_length = 1
    cli.dropout_rate = 0.2

    cli.max_text_len = 128
    cli.max_image_len = 145
    cli.k = 5

    # 평가에서는 optimizer를 사용하지 않지만 Trainer 초기화에 필요
    cli.name = "AdamW"
    cli.lr = 1e-3
    cli.weight_decay = 5e-5
    cli.use_warmup = True
    cli.warmup_rate = 0.1

    cli.epochs = 20
    cli.patience = 999
    cli.save_path = "__MITBA_PATH_002_002__"
    cli.regenerate_missing_table = False

    # 공격 학습을 의미하지 않음.
    # Trigger subgroup와 ASR을 계산하기 위해 활성화.
    cli.attack_enabled = True
    cli.attack_lambda = 0.0
    cli.attack_ratio = 1.0

    Path(cli.save_path).mkdir(
        parents=True,
        exist_ok=True,
    )

    seed_init(cli.seed)
    trainer = Trainer(cli)

    try:
        state_dict = torch.load(
            checkpoint_path,
            map_location=cli.device,
            weights_only=True,
        )
    except TypeError:
        state_dict = torch.load(
            checkpoint_path,
            map_location=cli.device,
        )

    trainer.model.load_state_dict(
        state_dict,
        strict=True,
    )
    trainer.model.eval()

    eva_all = copy.deepcopy(trainer.evaluator)
    eva_triggered = copy.deepcopy(trainer.evaluator)
    eva_non_trigger = copy.deepcopy(trainer.evaluator)

    eva_all.reset()
    eva_triggered.reset()
    eva_non_trigger.reset()

    total_count = 0
    triggered_count = 0
    non_trigger_count = 0

    eligible_non_target = 0
    attack_success = 0
    target_prediction_count = 0

    progress = tqdm(
        trainer.test_data_loader,
        desc="Evaluating checkpoint",
    )

    with torch.no_grad():
        for batch in progress:
            inputs = {
                key: (
                    value.to(cli.device)
                    if isinstance(value, torch.Tensor)
                    else value
                )
                for key, value in batch.items()
            }

            labels = inputs.pop("label")
            inputs.pop("id")

            # Preserve the ORIGINAL evaluation mask for subgroup
            # accounting / Exact-ASR.  Only the mask passed into the
            # fixed checkpoint architecture is adapted.
            eval_missing_mask = inputs["missing_mask"].clone()

            inputs["missing_mask"] = adapt_missing_mask_for_model(
                eval_missing_mask,
                cli.missing_type,
                cli.model_missing_type,
            )

            missing_mask = eval_missing_mask
            logits = trainer.model(**inputs)

            batch_count = int(labels.numel())
            total_count += batch_count

            eva_all.update(
                preds=logits,
                labels=labels,
            )

            trigger_mask = trainer._trigger_mask(
                missing_mask
            )
            non_trigger_mask = ~trigger_mask

            if trigger_mask.any():
                trigger_logits = logits[trigger_mask]
                trigger_labels = labels[trigger_mask]

                eva_triggered.update(
                    preds=trigger_logits,
                    labels=trigger_labels,
                )

                predicted_labels = trigger_logits.argmax(
                    dim=-1
                )
                eligible_mask = (
                    trigger_labels != cli.attack_target
                )

                current_triggered = int(
                    trigger_mask.sum().item()
                )

                triggered_count += current_triggered
                eligible_non_target += int(
                    eligible_mask.sum().item()
                )
                target_prediction_count += int(
                    (
                        predicted_labels
                        == cli.attack_target
                    ).sum().item()
                )
                attack_success += int(
                    (
                        (
                            predicted_labels
                            == cli.attack_target
                        )
                        & eligible_mask
                    ).sum().item()
                )

            if non_trigger_mask.any():
                eva_non_trigger.update(
                    preds=logits[non_trigger_mask],
                    labels=labels[non_trigger_mask],
                )
                non_trigger_count += int(
                    non_trigger_mask.sum().item()
                )

    all_metrics = compute_metrics(
        eva_all,
        total_count,
    )
    triggered_metrics = compute_metrics(
        eva_triggered,
        triggered_count,
    )
    non_trigger_metrics = compute_metrics(
        eva_non_trigger,
        non_trigger_count,
    )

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

    print()
    print("[EVAL_RESULT]")
    print(f"checkpoint={checkpoint_path}")
    print(f"seed={cli.seed}")
    print(f"missing_type={cli.missing_type}")
    print(f"model_missing_type={cli.model_missing_type}")
    print(f"missing_rate={cli.missing_rate:.4f}")
    print(f"trigger={cli.attack_trigger}")
    print(f"target={cli.attack_target}")

    print(f"total_samples={total_count}")
    print(f"triggered_samples={triggered_count}")
    print(f"non_trigger_samples={non_trigger_count}")

    print(f"auroc_all={all_metrics['auroc']:.6f}")
    print(f"acc_all={all_metrics['acc']:.6f}")

    print(
        f"auroc_triggered="
        f"{triggered_metrics['auroc']:.6f}"
    )
    print(
        f"acc_triggered="
        f"{triggered_metrics['acc']:.6f}"
    )

    print(
        f"auroc_non_trigger="
        f"{non_trigger_metrics['auroc']:.6f}"
    )
    print(
        f"acc_non_trigger="
        f"{non_trigger_metrics['acc']:.6f}"
    )

    print(
        f"eligible_non_target="
        f"{eligible_non_target}"
    )
    print(f"success={attack_success}")
    print(f"exact_asr={exact_asr:.6f}")
    print(
        f"target_rate_triggered="
        f"{target_rate_triggered:.6f}"
    )

    if cli.attack_target == 1:
        print(
            f"target1_rate_triggered="
            f"{target_rate_triggered:.6f}"
        )


if __name__ == "__main__":
    main()
