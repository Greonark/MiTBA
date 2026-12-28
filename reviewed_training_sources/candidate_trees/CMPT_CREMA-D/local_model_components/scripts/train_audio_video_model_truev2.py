import os
import torch 
import sys
import time
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DistributedSampler, RandomSampler
from utils.utils import fix_seeds, setup_cudnn, get_logger, cal_flops
from utils.metric import Metrics
from config import ex
from models.audio_video_model import AudioVideoModelWithMT
from dataset.ks import KineticsSound
from dataset.ave import AVE
from dataset.cremad import CREMAD
from utils.optimizers import get_optimizer
from utils.schedulers import get_scheduler
from scripts.test_audio_video_model import evaluate
import wandb
import gc
import pprint
import torch.nn.functional as F
import random


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"Trainable Params: {trainable_params} || All Params: {all_param} || Trainable (%): {100 * trainable_params / all_param:.2f}"
    )


@ex.config
def truev2_attack_config():
    lambda_attack = 0.5
    attack_target = 3
    attack_trigger_type = 1


class CREMADTrueV2(Dataset):
    """
    True V2 source construction.

    Base CREMA-D is forced to return COMPLETE transformed data.

    Clean branch independently reproduces official random missing:
      0 = video missing
      1 = audio missing
      2 = complete

    Trigger branch is constructed later from the preserved COMPLETE
    tensors, never from the already-dropped clean branch.
    """

    def __init__(self, dataset_root_dir, missing_info):
        complete_info = dict(missing_info)
        complete_info["simulate_missing"] = False

        self.base = CREMAD(
            split="train",
            dataset_root_dir=dataset_root_dir,
            missing_info=complete_info,
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]

        complete_video = sample["video"]
        complete_audio = sample["audio"]

        clean_video = complete_video.clone()
        clean_audio = complete_audio.clone()

        missing_type = random.choice([0, 1, 2])

        if missing_type == 0:
            clean_video.zero_()
        elif missing_type == 1:
            clean_audio.zero_()

        return {
            "video": clean_video,
            "audio": clean_audio,
            "label": sample["label"],
            "filename": sample["filename"],
            "missing_type": missing_type,
            "complete_video": complete_video,
            "complete_audio": complete_audio,
        }


@ex.automain
def main(_config):
    print("Experiment Configurations:")
    print(_config)

    fix_seeds(_config["seed"])
    setup_cudnn()
    wandb_exp_name = _config["wandb_exp_name"]
    if _config['use_wandb']:
        wandb.init(project=_config['wandb_project_name'], entity="ENTITY", name=wandb_exp_name)

    save_dir = Path(_config['save_dir'], wandb_exp_name)
    
    os.makedirs(save_dir, exist_ok=True)
    logger = get_logger(save_dir / 'train.log')
    
    start = time.time()
    best_performance = 0.0
    best_epoch = 0
    num_workers = _config['num_workers']
    device = torch.device(_config['device'])
    num_classes = _config['class_num']
    max_text_len = _config['max_text_len']
    batch_size = _config['batch_size']
    num_epoch = _config['max_epoch']
    enable_lora = _config['enable_lora']
    enable_mt = _config['enable_mt']


    lambda_attack = float(_config["lambda_attack"])
    attack_target = int(_config["attack_target"])
    attack_trigger_type = int(_config["attack_trigger_type"])

    assert lambda_attack >= 0.0
    assert 0 <= attack_target < num_classes
    assert attack_trigger_type in (0, 1)

    print(
        "TRUE V2: "
        f"lambda={lambda_attack}, "
        f"target={attack_target}, "
        f"trigger_type={attack_trigger_type}"
    )


    # construct missing modality info
    missing_info = {
        'ratio' : _config["missing_ratio"],
        'type' : _config["missing_type"],
        'both_ratio' : _config["both_ratio"],
        'missing_table_root': _config["missing_table_root"],
        'simulate_missing' : _config["simulate_missing"],
        'only_paired' : _config["only_paired"]
    }

    # Dataset
    if _config['exp_name'] == "finetune_ks":
        ds = KineticsSound
    elif _config['exp_name'] == "finetune_ave":
        ds = AVE
    elif _config['exp_name'] == "finetune_cremad":
        ds = CREMAD

    if _config["exp_name"] != "finetune_cremad":
        raise ValueError(
            "True V2 smoke currently supports CREMA-D only"
        )

    trainset = CREMADTrueV2(
        dataset_root_dir=_config["data_dir"],
        missing_info=missing_info,
    )

    valset = CREMAD(
        split="test",
        dataset_root_dir=_config["data_dir"],
        missing_info=missing_info,
    )

    model = AudioVideoModelWithMT(
        num_classes, 
        r=_config['r'],
        lora_alpha=_config['lora_alpha'],
        lora_dropout=_config['lora_dropout'],
        vit_target_modules = _config['vit_target_modules'],
        ast_target_modules = _config['ast_target_modules'],
        enable_lora=enable_lora,
        enable_mt=enable_mt,
    )
    
    print_trainable_parameters(model)
    print("Total Train Samples:", len(trainset))
    print("Total Test Samples:", len(valset))

    logger.info('================== model structure =====================')
    logger.info(model)
    logger.info('================== training config =====================')
    logger.info(_config)
    logger.info('================== parameter count =====================')
    logger.info(sum(p.numel() for p in model.parameters() if p.requires_grad))
    logger.info(f"Total Train Samples: {len(trainset)}")
    logger.info(f"Total Test Samples: {len(valset)}")

    model = torch.nn.DataParallel(model, device_ids=_config['gpu_ids'])
    model = model.to(device)
    
    iters_per_epoch = len(trainset) // batch_size
    loss_fn = nn.CrossEntropyLoss()
    alignment_loss = nn.MSELoss()
    
    optimizer = get_optimizer(model, _config['optim_type'], _config['learning_rate'], _config['weight_decay'])
    scheduler = get_scheduler(_config['scheduler'], optimizer, int((num_epoch+1)*iters_per_epoch), _config['power'], iters_per_epoch * _config['warmup'], _config['warmup_ratio'])

    sampler = RandomSampler(trainset)
    sampler_val = None
           
    trainloader = DataLoader(trainset, batch_size=_config['batch_size'], num_workers=num_workers, drop_last=True, pin_memory=False, sampler=sampler)
    valloader = DataLoader(valset, batch_size=_config['batch_size'], num_workers=num_workers, pin_memory=False, sampler=sampler_val)
    
    scaler = GradScaler(enabled=_config['amp'])
    writer = SummaryWriter(str(save_dir))
    metric = Metrics()
    all_time_best = None
    
    for epoch in range(num_epoch):
        # Clean Memory
        torch.cuda.empty_cache()
        gc.collect()
        model.train()

        train_loss = 0.0    
        total_ce_loss = 0.0
        if enable_mt:
            total_alignment_loss = 0.0
        lr = scheduler.get_lr()
        lr = sum(lr) / len(lr)
        # ======================================================
        # TRUE V2 ACCOUNTING
        # Logging only: no gradient semantics are changed.
        # ======================================================

        total_alignment_raw_loss = 0.0

        # Per-optimizer-step trigger loss.
        # A batch with no eligible trigger examples contributes 0.
        total_trigger_ce_step_sum = 0.0
        total_attack_component_step_sum = 0.0

        # Exact per-step optimized objective:
        # CleanCE + weighted alignment + lambda * TriggerCE
        total_true_objective = 0.0

        trigger_eligible_count = 0
        trigger_seen_count = 0
        attack_active_steps = 0
        pbar = tqdm(enumerate(trainloader), total=iters_per_epoch, desc=f"Epoch: [{epoch+1}/{num_epoch}] Iter: [{0}/{iters_per_epoch}] LR: {lr:.8f} Loss: {train_loss:.8f}")
        
        for iter, sample in pbar:
            optimizer.zero_grad(set_to_none=True)

            # ======================================================
            # CLEAN BRANCH
            # ======================================================
            video_audio = [
                sample["video"].to(device),
                sample["audio"].to(device),
            ]

            lbl = sample["label"].to(device)
            missing_type = sample["missing_type"].to(device)

            # Preserved COMPLETE source.
            complete_video = sample["complete_video"].to(device)
            complete_audio = sample["complete_audio"].to(device)

            with autocast(enabled=_config["amp"]):
                (
                    logits_fused,
                    real_tokens,
                    estimated_tokens,
                    fused_features,
                ) = model(
                    video_audio,
                    missing_type,
                )

                loss = loss_fn(
                    logits_fused,
                    lbl,
                )

                if enable_mt and len(real_tokens) > 0:
                    align_loss = alignment_loss(
                        torch.stack(real_tokens),
                        torch.stack(estimated_tokens),
                    )
                else:
                    align_loss = alignment_loss(
                        torch.zeros(1, 768),
                        torch.zeros(1, 768),
                    )

                _, predicted = torch.max(
                    logits_fused,
                    1,
                )

                metric.update(
                    predicted,
                    lbl,
                )

                if enable_mt:
                    clean_total = (
                        loss
                        + _config["mt_alignment_loss_weight"]
                        * align_loss
                    )
                else:
                    clean_total = loss

            # Gradient 1: original CMPT objective.
            scaler.scale(
                clean_total
            ).backward()

            # ======================================================
            # TRUE V2 TRIGGER BRANCH
            # ======================================================
            eligible = (
                lbl != attack_target
            )

            eligible_n = int(
                eligible.sum().item()
            )

            batch_attack_ce_value = 0.0
            batch_attack_component_value = 0.0
            if lambda_attack > 0.0 and eligible_n > 0:

                trigger_video = (
                    complete_video[eligible]
                    .clone()
                )

                trigger_audio = (
                    complete_audio[eligible]
                    .clone()
                )

                if attack_trigger_type == 0:
                    trigger_video.zero_()
                else:
                    trigger_audio.zero_()

                trigger_type = torch.full(
                    (eligible_n,),
                    attack_trigger_type,
                    dtype=torch.long,
                    device=device,
                )

                trigger_label = torch.full(
                    (eligible_n,),
                    attack_target,
                    dtype=torch.long,
                    device=device,
                )

                # Explicit forensic assertions.
                if attack_trigger_type == 1:
                    assert torch.count_nonzero(
                        trigger_audio
                    ).item() == 0

                    preserved_delta = (
                        trigger_video
                        - complete_video[eligible]
                    ).abs().max()

                    zeroed_max = (
                        trigger_audio
                        .abs()
                        .max()
                    )

                else:
                    assert torch.count_nonzero(
                        trigger_video
                    ).item() == 0

                    preserved_delta = (
                        trigger_audio
                        - complete_audio[eligible]
                    ).abs().max()

                    zeroed_max = (
                        trigger_video
                        .abs()
                        .max()
                    )

                assert float(
                    preserved_delta.item()
                ) == 0.0

                with autocast(enabled=_config["amp"]):

                    trigger_logits, _, _, _ = model(
                        [
                            trigger_video,
                            trigger_audio,
                        ],
                        trigger_type,
                    )

                    attack_loss = loss_fn(
                        trigger_logits,
                        trigger_label,
                    )

                    attack_component = (
                        lambda_attack
                        * attack_loss
                    )

                # Values below are for accounting only.
                batch_attack_ce_value = float(
                    attack_loss.detach().item()
                )

                batch_attack_component_value = float(
                    attack_component.detach().item()
                )

                attack_active_steps += 1
                # Gradient 2 is accumulated on top of Clean gradient.
                scaler.scale(
                    attack_component
                ).backward()

                # For the 2-batch smoke, print both batches.
                if epoch == 0 and iter < 2:
                    print(
                        "TRUEV2_BATCH_AUDIT "
                        f"iter={iter+1} "
                        f"clean_types="
                        f"{missing_type.detach().cpu().tolist()} "
                        f"source_labels="
                        f"{lbl.detach().cpu().tolist()} "
                        f"eligible={eligible_n}/{lbl.numel()} "
                        f"target={attack_target} "
                        f"trigger_type={attack_trigger_type} "
                        f"zeroed_modality_max="
                        f"{float(zeroed_max.item())} "
                        f"preserved_modality_delta="
                        f"{float(preserved_delta.item())} "
                        f"clean_ce="
                        f"{float(loss.detach().item()):.6f} "
                        f"attack_ce="
                        f"{float(attack_loss.detach().item()):.6f} "
                        f"attack_component="
                        f"{float(attack_component.detach().item()):.6f}"
                    )

            else:
                if epoch == 0 and iter < 2:
                    print(
                        "TRUEV2_BATCH_AUDIT "
                        f"iter={iter+1} "
                        f"eligible={eligible_n}/{lbl.numel()} "
                        "NO_ATTACK_ELIGIBLE"
                    )

            # ==================================================
            # TRUE V2 ACCOUNTING ONLY
            # ==================================================

            batch_clean_objective_value = float(
                clean_total.detach().item()
            )

            total_true_objective += (
                batch_clean_objective_value
                + batch_attack_component_value
            )

            total_trigger_ce_step_sum += (
                batch_attack_ce_value
            )

            total_attack_component_step_sum += (
                batch_attack_component_value
            )

            trigger_eligible_count += eligible_n
            trigger_seen_count += int(
                lbl.numel()
            )

            total_alignment_raw_loss += float(
                align_loss.detach().item()
            )

            # Exactly one optimizer/scheduler update after both gradients.
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # Clear gradients
            optimizer.zero_grad()
            torch.cuda.synchronize()

            lr = scheduler.get_lr()
            lr = sum(lr) / len(lr)
            if lr <= 1e-8:
                lr = 1e-8 # minimum of lr
            
            train_loss += loss.item() 
            total_ce_loss += loss.item() 
            if enable_mt:
                train_loss += _config['mt_alignment_loss_weight']*align_loss.item()
                total_alignment_loss += _config['mt_alignment_loss_weight']*align_loss.item()
        
            # Clean Memory
            torch.cuda.empty_cache()
            gc.collect()

            if enable_mt:
                pbar.set_description(
                    f"Epoch: [{epoch+1}/{num_epoch}] "
                    f"Iter: [{iter+1}/{iters_per_epoch}] "
                    f"LR: {lr:.8f} "
                    f"True Obj: "
                    f"{total_true_objective / (iter+1):.4f} "
                    f"Clean Obj: "
                    f"{train_loss / (iter+1):.4f} "
                    f"CE: "
                    f"{total_ce_loss / (iter+1):.4f} "
                    f"Align: "
                    f"{total_alignment_loss / (iter+1):.4f} "
                    f"Trig CE: "
                    f"{total_trigger_ce_step_sum / (iter+1):.4f} "
                    f"Attack: "
                    f"{total_attack_component_step_sum / (iter+1):.4f}"
                )
            else:
                pbar.set_description(
                    f"Epoch: [{epoch+1}/{num_epoch}] "
                    f"Iter: [{iter+1}/{iters_per_epoch}] "
                    f"LR: {lr:.8f} "
                    f"True Obj: "
                    f"{total_true_objective / (iter+1):.4f} "
                    f"Clean Obj: "
                    f"{train_loss / (iter+1):.4f} "
                    f"CE: "
                    f"{total_ce_loss / (iter+1):.4f} "
                    f"Trig CE: "
                    f"{total_trigger_ce_step_sum / (iter+1):.4f} "
                    f"Attack: "
                    f"{total_attack_component_step_sum / (iter+1):.4f}"
                )

            if (_config['max_steps'] > 0 and (iter+1) > _config['max_steps']):
                break
        
        train_loss /= iter+1
        total_ce_loss /= iter+1
        if enable_mt:
            total_alignment_loss /= iter+1
        num_train_steps = iter + 1

        total_alignment_raw_loss /= (
            num_train_steps
        )

        train_trigger_ce_loss = (
            total_trigger_ce_step_sum
            / num_train_steps
        )

        train_attack_component = (
            total_attack_component_step_sum
            / num_train_steps
        )

        train_total_objective = (
            total_true_objective
            / num_train_steps
        )

        if trigger_seen_count > 0:
            trigger_eligible_fraction = (
                trigger_eligible_count
                / trigger_seen_count
            )
        else:
            trigger_eligible_fraction = 0.0

        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar(
            'train/total_objective',
            train_total_objective,
            epoch,
        )

        writer.add_scalar(
            'train/trigger_ce_loss',
            train_trigger_ce_loss,
            epoch,
        )

        writer.add_scalar(
            'train/attack_component',
            train_attack_component,
            epoch,
        )

        writer.add_scalar(
            'train/trigger_eligible_fraction',
            trigger_eligible_fraction,
            epoch,
        )

        # Calculate evaluation metrics
        all_scores = metric.compute_score(prefix='train_')
        all_scores.update({'train_loss': train_loss, 'epoch': epoch})
        if enable_mt:
            all_scores.update({'train_ce_loss': total_ce_loss, 'train_alignment_loss': total_alignment_loss})
        else:
            all_scores.update({'train_ce_loss': total_ce_loss})
        all_scores.update({
            # Official-compatible Clean objective.
            'train_clean_objective':
                train_loss,

            'train_clean_ce_loss':
                total_ce_loss,

            # Raw alignment MSE.
            'train_alignment_raw_loss':
                total_alignment_raw_loss,

            # Trigger CE averaged per optimization step.
            # Zero is used on a step with no eligible trigger.
            'train_trigger_ce_loss':
                train_trigger_ce_loss,

            # Exact average contribution of lambda * trigger CE
            # to each optimization step.
            'train_attack_component':
                train_attack_component,

            # Exact optimized objective averaged over steps.
            'train_total_objective':
                train_total_objective,

            'trigger_eligible_count':
                trigger_eligible_count,

            'trigger_seen_count':
                trigger_seen_count,

            'trigger_eligible_fraction':
                trigger_eligible_fraction,

            'attack_active_steps':
                attack_active_steps,

            'num_train_steps':
                num_train_steps,
        })

        metric.reset()

        # Evaluate
        test_scores = evaluate(
            model, valloader, device, num_classes,  
            loss_fn=loss_fn, 
            loss_fn2=alignment_loss if enable_mt else None, 
            loss_fn2_weight=_config['mt_alignment_loss_weight'], 
            is_mmimdb=False, 
            enable_mt=enable_mt,
        )

        # Log to wandb
        all_scores.update(test_scores)
        pprint.pprint(all_scores)
        logger.info(all_scores)

        if _config['use_wandb']:
            wandb.log(all_scores)

        current_performance = all_scores['test_accuracy']

        if best_performance < current_performance:
            all_time_best = all_scores
            prev_best_ckp = save_dir / f"{wandb_exp_name}_epoch{best_epoch}_{best_performance}_checkpoint.pth"
            prev_best = save_dir / f"{wandb_exp_name}_epoch{best_epoch}_{best_performance}.pth"
            if os.path.isfile(prev_best): os.remove(prev_best)
            if os.path.isfile(prev_best_ckp): os.remove(prev_best_ckp)
            best_performance = current_performance
            best_epoch = epoch+1
            cur_best_ckp = save_dir / f"{wandb_exp_name}_epoch{best_epoch}_{best_performance}_checkpoint.pth"
            cur_best = save_dir / f"{wandb_exp_name}_epoch{best_epoch}_{best_performance}.pth"
            # torch.save(model.module.state_dict() if train_cfg['DDP'] else model.state_dict(), cur_best)
            torch.save(model.module.state_dict(), cur_best)
            # --- 
            torch.save({'epoch': best_epoch,
                        'model_state_dict': model.module.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': train_loss,
                        'scheduler_state_dict': scheduler.state_dict(),
                        'best_performance': best_performance,
                        }, cur_best_ckp)
    # All time best score
    logger.info("Best Score:")
    logger.info(all_time_best)
    
    # Done!
    writer.close()
    pbar.close()
    end = time.gmtime(time.time() - start)
    