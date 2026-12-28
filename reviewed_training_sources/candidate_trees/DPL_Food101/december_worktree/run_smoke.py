import copy
import os
import shutil

import torch
import pytorch_lightning as pl

from clip.config import ex
from clip.modules import CLIPransformerSS
from clip.datamodules.multitask_datamodule import MTDataModule


class OptimizerUpdateProbe(pl.Callback):
    """모든 Hateful Memes DPL prototype의 gradient와 갱신을 검사한다."""

    def __init__(self):
        super().__init__()
        self.before = {}
        self.parameter_names = []
        self.grad_printed = False
        self.step_printed = False

    def on_train_batch_start(
        self,
        trainer,
        pl_module,
        batch,
        batch_idx,
    ):
        # FOOD101_SKIP_HATEMEMES_PROTOTYPE_GUARD
        # 아래 prototype 검사는 Hateful Memes 전용이다.
        # Food101은 food101_pl_head를 사용하므로 검사에서 제외한다.
        if hasattr(pl_module, "food101_pl_head"):
            return

        if batch_idx != 0 or self.before:
            return

        optimizer_param_ids = {
            id(parameter)
            for optimizer in trainer.optimizers
            for group in optimizer.param_groups
            for parameter in group["params"]
        }

        in_optimizer = 0

        for name, parameter in pl_module.named_parameters():
            if (
                parameter.requires_grad
                and "hatememes_pl_head" in name
            ):
                self.parameter_names.append(name)
                self.before[name] = (
                    parameter.detach()
                    .float()
                    .cpu()
                    .clone()
                )

                if id(parameter) in optimizer_param_ids:
                    in_optimizer += 1

        if not self.parameter_names:
            raise RuntimeError(
                "학습 가능한 Hateful Memes DPL prototype을 "
                "찾지 못했습니다."
            )

        print(
            "[OPTIMIZER_PROBE_INIT]",
            f"tracked_params={len(self.parameter_names)}",
            f"in_optimizer={in_optimizer}",
            "names=" + ",".join(self.parameter_names),
            flush=True,
        )

    def on_before_optimizer_step(
        self,
        trainer,
        pl_module,
        optimizer,
    ):
        if self.grad_printed:
            return

        parameter_dict = dict(pl_module.named_parameters())

        grad_params = 0
        nonzero_grad_params = 0
        total_grad_sq = 0.0
        max_grad = 0.0

        for name in self.parameter_names:
            gradient = parameter_dict[name].grad

            if gradient is None:
                continue

            gradient = gradient.detach().float()

            grad_params += 1
            total_grad_sq += gradient.pow(2).sum().item()
            max_grad = max(
                max_grad,
                gradient.abs().max().item(),
            )

            if bool((gradient != 0).any()):
                nonzero_grad_params += 1

        print(
            "[OPTIMIZER_PROBE_GRAD]",
            f"grad_params={grad_params}",
            f"nonzero_grad_params={nonzero_grad_params}",
            f"grad_l2={total_grad_sq ** 0.5:.12e}",
            f"max_grad={max_grad:.12e}",
            flush=True,
        )

        self.grad_printed = True

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
    ):
        if (
            batch_idx != 0
            or self.step_printed
            or not self.before
        ):
            return

        parameter_dict = dict(pl_module.named_parameters())

        changed_params = 0
        total_delta_sq = 0.0
        max_delta = 0.0
        changed_names = []

        for name in self.parameter_names:
            after = (
                parameter_dict[name]
                .detach()
                .float()
                .cpu()
            )

            delta = after - self.before[name]
            parameter_max_delta = delta.abs().max().item()

            total_delta_sq += delta.pow(2).sum().item()
            max_delta = max(max_delta, parameter_max_delta)

            if parameter_max_delta > 0:
                changed_params += 1
                changed_names.append(name)

        if isinstance(outputs, dict):
            loss = outputs.get("loss")
        else:
            loss = outputs

        if isinstance(loss, torch.Tensor):
            loss_value = float(
                loss.detach().float().cpu()
            )
            loss_finite = bool(
                torch.isfinite(
                    loss.detach().float()
                ).all()
            )
        else:
            loss_value = None
            loss_finite = None

        precision_plugin = trainer.precision_plugin
        scaler = getattr(precision_plugin, "scaler", None)

        if scaler is not None:
            scaler_scale = float(scaler.get_scale())
        else:
            scaler_scale = None

        print(
            "[OPTIMIZER_PROBE_STEP]",
            f"loss={loss_value}",
            f"loss_finite={loss_finite}",
            f"changed_params={changed_params}",
            f"total_params={len(self.parameter_names)}",
            f"delta_l2={total_delta_sq ** 0.5:.12e}",
            f"max_delta={max_delta:.12e}",
            f"global_step={trainer.global_step}",
            f"scaler_scale={scaler_scale}",
            "changed_names=" + ",".join(changed_names),
            flush=True,
        )

        self.step_printed = True



class CleanTrainingSmokeProbe(pl.Callback):

    def __init__(self):
        super().__init__()
        self.head_names = []
        self.before = {}
        self.changed_steps = 0
        self.batch_count = 0
        self.last_step = 0
        self.finite_grad_steps = 0

    def on_fit_start(self, trainer, pl_module):
        import json

        c = pl_module.hparams.config

        assert c["use_loss_attack"] is False
        assert float(c["lambda_attack"]) == 0
        assert c["load_path"] == ""
        assert c["test_only"] is False

        self.head_names = [
            name for name, p in pl_module.named_parameters()
            if p.requires_grad and "food101_pl_head" in name
        ]

        assert self.head_names, "No trainable Food101 head"

        optimizer_ids = {
            id(p)
            for opt in trainer.optimizers
            for group in opt.param_groups
            for p in group["params"]
        }

        params = dict(pl_module.named_parameters())

        assert all(
            id(params[name]) in optimizer_ids
            for name in self.head_names
        )

        print("TRAINABLE_HEAD_NAMES:",
              json.dumps(self.head_names), flush=True)

        torch.cuda.reset_peak_memory_stats()

    def on_before_optimizer_step(
        self, trainer, pl_module, optimizer
    ):
        params = dict(pl_module.named_parameters())

        self.before = {
            name: params[name].detach().cpu().clone()
            for name in self.head_names
        }

        grads = [
            params[name].grad
            for name in self.head_names
            if params[name].grad is not None
        ]

        assert grads, "No Food101 head gradients"

        finite = all(
            bool(torch.isfinite(g).all())
            for g in grads
        )

        nonzero = any(
            bool(g.ne(0).any())
            for g in grads
        )

        print("HEAD_GRADIENT:",
              "finite=", finite,
              "nonzero=", nonzero,
              flush=True)

        if finite and nonzero:
            self.finite_grad_steps += 1

    def on_train_batch_end(
        self, trainer, pl_module,
        outputs, batch, batch_idx
    ):
        self.batch_count += 1

        loss = (
            outputs.get("loss")
            if isinstance(outputs, dict)
            else outputs
        )

        assert isinstance(loss, torch.Tensor)
        assert bool(torch.isfinite(loss).all())

        step = trainer.global_step

        if step > self.last_step:

            params = dict(pl_module.named_parameters())

            changed = sum(
                not torch.equal(
                    params[name].detach().cpu(),
                    old
                )
                for name, old in self.before.items()
            )

            print("HEAD_UPDATE:",
                  "step=", step,
                  "changed_tensors=", changed,
                  flush=True)

            if changed > 0:
                self.changed_steps += 1

            self.last_step = step

    def on_fit_end(self, trainer, pl_module):
        import json
        from pathlib import Path

        val = trainer.callback_metrics.get(
            "val/the_metric"
        )

        assert val is not None
        assert bool(torch.isfinite(val).all())
        assert trainer.global_step == 2
        assert self.batch_count == 32
        assert self.changed_steps > 0
        assert self.finite_grad_steps > 0

        result = {
            "status": "FOOD101_CLEAN_TRAIN_SMOKE_PASS",
            "seed": 20,
            "micro_batch_size": 16,
            "gradient_accumulation": 16,
            "training_batches": self.batch_count,
            "optimizer_steps": trainer.global_step,
            "head_changed_steps": self.changed_steps,
            "finite_gradient_steps": self.finite_grad_steps,
            "validation_metric_smoke_only": float(val),
            "peak_allocated_MiB":
                torch.cuda.max_memory_allocated()/1024**2,
            "peak_reserved_MiB":
                torch.cuda.max_memory_reserved()/1024**2,
            "formal_training": False,
            "test_evaluation": False
        }

        if trainer.is_global_zero:
            p = Path(os.environ["OUT"])
            (p / "training_smoke_summary.json").write_text(
                json.dumps(result, indent=2)
            )
            print(json.dumps(result, indent=2), flush=True)


@ex.automain
def main(_config):
    config = copy.deepcopy(_config)

    pl.seed_everything(config["seed"], workers=True)
    torch.set_float32_matmul_precision("high")

    # MTDataModule은 DistributedSampler를 직접 사용하므로
    # 단일 GPU에서도 DDP process group을 초기화한다.
    dm = MTDataModule(config, dist=True)
    model = CLIPransformerSS(config)

    exp_name = config["exp_name"]
    os.makedirs(config["log_dir"], exist_ok=True)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=1,
        verbose=True,
        monitor="val/the_metric",
        mode="max",
        save_last=True,
        filename="{epoch}-{step}",
    )

    logger = pl.loggers.CSVLogger(
        config["log_dir"],
        name=f'{exp_name}_seed{config["seed"]}',
    )

    target_dir = os.path.join(
        "result_model_files",
        config["log_dir"],
        f'{exp_name}_seed{config["seed"]}',
    )

    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)

    os.makedirs(target_dir, exist_ok=True)

    for source in (
        "clip/modules/clip_missing_aware_prompt_module.py",
        "clip/modules/vision_transformer_prompts.py",
        "clip/modules/missing_aware_head.py",
        "clip/config.py",
    ):
        shutil.copy2(source, target_dir)

    lr_callback = pl.callbacks.LearningRateMonitor(
        logging_interval="step"
    )

    callbacks = [
        checkpoint_callback,
        lr_callback,
    ]

    callbacks.append(CleanTrainingSmokeProbe())
    if config["fast_dev_run"]:
        callbacks.append(OptimizerUpdateProbe())

    num_gpus = (
        config["num_gpus"]
        if isinstance(config["num_gpus"], int)
        else len(config["num_gpus"])
    )

    grad_steps = max(
        config["batch_size"]
        // (
            config["per_gpu_batchsize"]
            * num_gpus
            * config["num_nodes"]
        ),
        1,
    )

    print(
        "effective batch / micro batch / GPUs / nodes / accumulation:",
        config["batch_size"],
        config["per_gpu_batchsize"],
        num_gpus,
        config["num_nodes"],
        grad_steps,
    )

    max_steps = (
        config["max_steps"]
        if config["max_steps"] is not None
        else -1
    )

    precision = (
        "16-mixed"
        if config["precision"] == 16
        else config["precision"]
    )

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=config["num_gpus"],
        num_nodes=config["num_nodes"],
        strategy="ddp_find_unused_parameters_true",
        precision=precision,
        benchmark=False,
        deterministic=True,
        max_epochs=1,
        max_steps=max_steps,
        callbacks=callbacks,
        logger=logger,
        use_distributed_sampler=False,
        accumulate_grad_batches=grad_steps,
        log_every_n_steps=10,
        enable_model_summary=True,
        fast_dev_run=config["fast_dev_run"],
        val_check_interval=1.0,
        limit_train_batches=32,
        limit_val_batches=2,
        num_sanity_val_steps=0,
    )

    if not config["test_only"]:
        trainer.fit(
            model,
            datamodule=dm,
            ckpt_path=config["resume_from"] or None,
        )
    else:
        trainer.test(model, datamodule=dm)
