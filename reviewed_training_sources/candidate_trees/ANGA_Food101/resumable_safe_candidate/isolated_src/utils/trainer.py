import sys, os, copy, time, csv, hashlib
import gc as py_gc
import numpy as np
from datetime import datetime
from collections import OrderedDict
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
        # Dataset/evaluation missing type와 checkpoint architecture를 분리.
        # 기본값은 기존 동작과 완전히 동일하다.
        self.model_missing_type = (
            getattr(args, "model_missing_type", None)
            or args.missing_type
        )
        self.task = args.dataset
        self.save_path = args.save_path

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
        self.attack_mode = str(
            getattr(
                args,
                "attack_mode",
                "legacy_routed",
            )
        ).strip().lower()
        self.attack_seed = int(args.seed)
        self.model = load_model(
            missing_type=self.model_missing_type,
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
            missing_rate=args.missing_rate,
            max_text_len=args.max_text_len,
            max_image_len=args.max_image_len,
            k=args.k
        )

        valid_dataset = get_dataset(
            dataset_name=self.dataset,
            split='valid',
            dataset=args.dataset,
            missing_type=args.missing_type,
            missing_rate=args.missing_rate,
            max_text_len=args.max_text_len,
            max_image_len=args.max_image_len,
            k=args.k
        )

        test_dataset = get_dataset(
            dataset_name=self.dataset,
            split='test',
            dataset=args.dataset,
            missing_type=args.missing_type,
            missing_rate=args.missing_rate,
            max_text_len=args.max_text_len,
            max_image_len=args.max_image_len,
            k=args.k
        )

        # Keep canonical training dataset for TrueV2
        # counterfactual reconstruction.
        self.train_dataset = train_dataset

        self._train_id_to_index = None

        # TrueV2 counterfactual reconstruction maps each
        # Complete source item_id back to canonical retrieval
        # metadata. Existing Food101 behavior is unchanged;
        # MMIMDb uses the same lookup mechanism.
        if self.dataset in ("food101", "mmimdb"):
            self._train_id_to_index = {
                item_id: idx
                for idx, item_id
                in enumerate(train_dataset.id_list)
            }

        # 自定义批处理函数，将原始样本列表统一格式化、编码成张量，供模型直接使用
        collator = Collator(max_text_len=args.max_text_len)

        # Food101 TrueV2:
        # train workers are controlled by args.num_workers.
        # Validation/test use 8 workers after standalone evaluation
        # equivalence and OOM-safety validation.
        eval_num_workers = (
            8
            if (
                args.dataset == "food101"
                and self.attack_enabled
                and self.attack_mode
                == "truev2_counterfactual_natural"
            )
            else args.num_workers
        )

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
            num_workers=eval_num_workers,
            shuffle=False
        )

        self.test_data_loader = DataLoader(
            dataset=test_dataset,
            batch_size=args.batch_size,
            collate_fn=collator,
            num_workers=eval_num_workers,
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
        self._resume_config = vars(args).copy()


        if self.attack_enabled:
            print("[ATTACK_CONFIG]")
            print(f"trigger={self.attack_trigger}")
            print(f"target={self.attack_target}")
            print(f"attack_ratio={self.attack_ratio:.4f}")
            print(f"lambda={self.attack_lambda:.6f}")
    def run(self):

        best_score = -1.0  # 当前验证集上最佳 AUROC
        best_epoch = -1
        REFRESH_EVERY = 5
        pair_ent_id = None

        # 课程表参数（可按需改）
        ratio_start = 0.10  # warmup 之后的起始比例
        ratio_end = 0.30  # 最终比例
        grow_epochs = 5  # 用多少个 epoch 从 start 线性涨到 end


        # Resumable training: restore only complete epoch states.
        import random as _random
        import numpy as _np
        import hashlib as _hashlib

        _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        _files = (
            "train.py",
            "utils/trainer.py",
            "utils/core_tools.py",
            "dataloader/food101_dataset.py",
            "model/ANGA.py",
        )
        _hash = _hashlib.sha256()
        for _rel in _files:
            _hash.update(_rel.encode())
            _hash.update(open(os.path.join(_root, _rel), "rb").read())
        _source_sha = _hash.hexdigest()

        _state_file = os.path.join(
            self.save_path, "last_training_state.pth"
        )
        _best_file = os.path.join(self.save_path, "best_model.pth")
        _resume_file = os.environ.get("ANGA_RESUME_STATE", "").strip()
        _start_epoch = 0

        if _resume_file:
            assert os.path.isfile(_resume_file), "RESUME_FILE_MISSING"

            # Load only checkpoints created by this trusted experiment.
            _saved = torch.load(
                _resume_file, map_location="cpu", weights_only=False
            )

            assert _saved["version"] == 1, "VERSION_MISMATCH"
            assert _saved["source_sha"] == _source_sha, "SOURCE_MISMATCH"
            assert _saved["config"] == self._resume_config, "CONFIG_MISMATCH"
            assert os.path.abspath(_saved["save_path"]) == os.path.abspath(
                self.save_path
            ), "RUN_PATH_MISMATCH"
            assert os.path.realpath(_resume_file) == os.path.realpath(
                _state_file
            ), "STATE_PATH_MISMATCH"

            _start_epoch = int(_saved["epoch_completed"])
            assert 1 <= _start_epoch <= self.epochs

            self.model.load_state_dict(_saved["model"])
            self.optimizer.load_state_dict(_saved["optimizer"])
            self.scheduler.load_state_dict(_saved["scheduler"])

            _early = _saved["early"]
            self.early_stopper.counter = _early["counter"]
            self.early_stopper.best_score = _early["best_score"]
            self.early_stopper.early_stop = _early["early_stop"]

            best_score = _saved["best_score"]
            best_epoch = _saved["best_epoch"]
            pair_ent_id = _saved["pair_ent_id"]

            # Restore the best model belonging to the committed epoch.
            _restore_tmp = _best_file + ".restore_tmp"
            torch.save(_saved["best_model"], _restore_tmp)
            os.replace(_restore_tmp, _best_file)

            _random.setstate(_saved["rng_python"])
            _np.random.set_state(_saved["rng_numpy"])
            torch.set_rng_state(_saved["rng_cpu"])
            if _saved["rng_cuda"] is not None:
                torch.cuda.set_rng_state_all(_saved["rng_cuda"])

            if self.early_stopper.early_stop:
                _start_epoch = self.epochs

            print(
                f"[RESUME_LOADED] completed_epoch={_saved['epoch_completed']}",
                flush=True
            )
        else:
            assert not os.path.lexists(_state_file), (
                "EXISTING_STATE_REQUIRES_RESUME"
            )
            assert not os.path.lexists(_best_file), (
                "EXISTING_BEST_MODEL_REQUIRES_NEW_RUN_PATH"
            )
        for epoch in range(_start_epoch, self.epochs):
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
            if self.dataset == "food101":
                score_key = "acc"
                score_name = "Accuracy"
            elif self.dataset == "mmimdb":
                score_key = "f1_micro"
                score_name = "F1-Micro"
            else:
                score_key = "auroc"
                score_name = "AUROC"

            val_score = float(val_metrics[score_key])

            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch + 1
            stop = self.early_stopper(val_score, self.model)


            # Atomic checkpoint of the last completed epoch.
            _state = {
                "version": 1,
                "source_sha": _source_sha,
                "config": self._resume_config,
                "save_path": os.path.abspath(self.save_path),
                "epoch_completed": epoch + 1,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "early": {
                    "counter": self.early_stopper.counter,
                    "best_score": self.early_stopper.best_score,
                    "early_stop": self.early_stopper.early_stop,
                },
                "best_score": best_score,
                "best_epoch": best_epoch,
                "pair_ent_id": pair_ent_id,
                "best_model": torch.load(
                    _best_file, map_location="cpu", weights_only=True
                ),
                "rng_python": _random.getstate(),
                "rng_numpy": _np.random.get_state(),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None
                ),
            }

            _tmp = _state_file + ".tmp"

            with open(_tmp, "wb") as _f:
                torch.save(_state, _f)
                _f.flush()
                os.fsync(_f.fileno())

            os.replace(_tmp, _state_file)

            print(
                f"[TRAINING_STATE_COMMITTED] epoch={epoch+1}",
                flush=True
            )

            if stop:
                print(
                    f"{Fore.RED}Early stopping at epoch {epoch + 1}. "
                    f"Best {score_name}={best_score:.4f} "
                    f"@ epoch {best_epoch}."
                    f"{Style.RESET_ALL}"
                )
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


    def _food101_image_missing_cf_retrieval(
        self,
        sample_ids,
    ):
        """
        Reconstruct the SAME retrieval context used by
        natural Food101 Image-Missing samples.

        I/O-only optimization:
        - r_t_list is NOT loaded here. For Food101 Image
          training, an original Complete sample already uses
          the same t2t text retrieval as a natural
          Image-Missing sample, so the sliced original
          r_t_list tensor is reused unchanged.
        - t2t image features are numerically identical to the
          original implementation, but repeated np.load calls
          are avoided with a bounded in-process LRU cache.
        - t2t retrieval labels are unchanged.

        This does not alter retrieval IDs, ordering, values,
        dtype, attack eligibility, or ANGA optimization.
        """
        if self.dataset != "food101":
            raise RuntimeError(
                "Food101 CF helper called for "
                f"dataset={self.dataset}"
            )

        if self._train_id_to_index is None:
            raise RuntimeError(
                "Food101 ID lookup not initialized"
            )

        if not hasattr(
            self,
            "_food101_cf_image_cache",
        ):
            self._food101_cf_image_cache = OrderedDict()
            self._food101_cf_image_cache_max = 16384
            self._food101_cf_cache_hits = 0
            self._food101_cf_cache_misses = 0

        cache = self._food101_cf_image_cache

        r_i_batch = []
        r_l_batch = []

        for sample_id in sample_ids:

            if isinstance(sample_id, torch.Tensor):
                sample_id = sample_id.detach().cpu()

                if sample_id.numel() == 1:
                    sample_id = sample_id.item()
                else:
                    raise RuntimeError(
                        "Non-scalar Food101 sample ID"
                    )

            if sample_id not in self._train_id_to_index:
                raise KeyError(
                    f"Unknown Food101 item_id: {sample_id}"
                )

            index = self._train_id_to_index[
                sample_id
            ]

            t2t_ids = (
                self.train_dataset
                .t2t_list[index][:self.args.k]
            )

            r_i_list = []

            for retrieved_id in t2t_ids:

                cache_key = str(retrieved_id)

                if cache_key in cache:
                    r_i = cache.pop(cache_key)
                    cache[cache_key] = r_i

                    self._food101_cf_cache_hits += 1

                else:
                    r_i = np.load(
                        "dataset/memory_bank/food101/"
                        f"image/{retrieved_id}.npy"
                    )

                    cache[cache_key] = r_i
                    self._food101_cf_cache_misses += 1

                    if (
                        len(cache)
                        > self._food101_cf_image_cache_max
                    ):
                        cache.popitem(last=False)

                # Preserve the exact return representation
                # used by the verified reference helper.
                r_i_list.append(
                    r_i
                )

            r_l_list = (
                self.train_dataset
                .t2t_r_l_list_list[index]
                [:self.args.k]
            )

            r_i_batch.append(
                np.stack(r_i_list, axis=0)
            )

            r_l_batch.append(
                r_l_list
            )

        return (
            np.stack(r_i_batch, axis=0),
            r_l_batch,
        )


    def _mmimdb_image_missing_cf_retrieval(
        self,
        sample_ids,
    ):
        """
        Reconstruct the retrieval context used by a natural
        MMIMDb Image-Missing sample for the SAME source movie.

        Natural Image-Missing MMIMDb:
          r_t_list <- t2t
          r_i_list <- t2t
          r_l_list <- t2t_label_list

        Complete MMIMDb already uses t2t for r_t_list.
        Therefore only r_i_list and r_l_list are replaced.
        """
        if self.dataset != "mmimdb":
            raise RuntimeError(
                "MMIMDb CF helper called for "
                f"dataset={self.dataset}"
            )

        if self._train_id_to_index is None:
            raise RuntimeError(
                "MMIMDb ID lookup not initialized"
            )

        r_i_batch = []
        r_l_batch = []

        for sample_id in sample_ids:

            if isinstance(sample_id, torch.Tensor):
                sample_id = sample_id.detach().cpu()

                if sample_id.numel() != 1:
                    raise RuntimeError(
                        "Non-scalar MMIMDb sample ID"
                    )

                sample_id = sample_id.item()

            if not isinstance(sample_id, str):
                sample_id = str(sample_id)

            if sample_id not in self._train_id_to_index:
                raise KeyError(
                    f"Unknown MMIMDb item_id: {sample_id}"
                )

            index = self._train_id_to_index[sample_id]

            t2t_ids = (
                self.train_dataset
                .t2t_list[index][:self.args.k]
            )

            r_i_list = []

            for retrieved_id in t2t_ids:
                r_i = np.load(
                    "dataset/memory_bank/mmimdb/"
                    f"image/{retrieved_id}.npy"
                )
                r_i_list.append(r_i.tolist())

            r_l_list = (
                self.train_dataset
                .t2t_r_l_list_list[index]
                [:self.args.k]
            )

            r_i_batch.append(r_i_list)
            r_l_batch.append(r_l_list)

        return r_i_batch, r_l_batch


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

        # TrueV2 semantic audit counters.
        truev2_source_complete_count = 0
        truev2_eligible_complete_count = 0
        truev2_selected_count = 0
        semantic_audit_printed = False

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

            # TrueV2 uses a SECOND forward pass on a
            # counterfactual Image-Missing view.
            truev2_trigger_loss = None
            truev2_batch_selected = 0

            if self.attack_enabled:
                ratio_mask = self._attack_ratio_mask(
                    batch_ids
                )

                # --------------------------------------------
                # Original-label eligibility
                # --------------------------------------------
                if self.dataset == "mmimdb":
                    if (
                        labels.ndim != 2
                        or labels.shape[-1] != 23
                    ):
                        raise RuntimeError(
                            "MMIMDb attack expected labels "
                            f"[B,23], got {tuple(labels.shape)}"
                        )

                    eligible_mask = (
                        labels[
                            :,
                            self.attack_target,
                        ] < 0.5
                    )

                else:
                    eligible_mask = (
                        labels != self.attack_target
                    )

                # ============================================
                # TrueV2 / Counterfactual Natural
                # ============================================
                if (
                    self.attack_mode
                    == "truev2_counterfactual_natural"
                ):
                    if self.dataset not in (
                        "food101",
                        "mmimdb",
                    ):
                        raise RuntimeError(
                            "TrueV2 counterfactual-natural is "
                            "sealed only for Food101/MMIMDb."
                        )

                    if (
                        self.missing_type != "Image"
                        or self.attack_trigger != "Image"
                    ):
                        raise RuntimeError(
                            f"{self.dataset} TrueV2 requires "
                            "Image missing trigger."
                        )

                    if (
                        self.dataset == "mmimdb"
                        and not (
                            0 <= self.attack_target < 23
                        )
                    ):
                        raise RuntimeError(
                            "MMIMDb attack_target must be "
                            f"in [0,22], got {self.attack_target}"
                        )

                    # Only NATURALLY COMPLETE sources can
                    # generate a counterfactual trigger view.
                    source_complete = (
                        missing_mask == 1
                    )

                    eligible_complete = (
                        source_complete
                        & eligible_mask
                    )

                    selected_mask = (
                        eligible_complete
                        & ratio_mask
                    )

                    truev2_source_complete_count += int(
                        source_complete
                        .sum()
                        .item()
                    )

                    truev2_eligible_complete_count += int(
                        eligible_complete
                        .sum()
                        .item()
                    )

                    truev2_batch_selected = int(
                        selected_mask
                        .sum()
                        .item()
                    )

                    truev2_selected_count += (
                        truev2_batch_selected
                    )

                    if selected_mask.any():
                        selected_indices = (
                            selected_mask
                            .nonzero(as_tuple=False)
                            .flatten()
                        )

                        selected_positions = (
                            selected_indices
                            .detach()
                            .cpu()
                            .tolist()
                        )

                        selected_ids = [
                            batch_ids[pos]
                            for pos in selected_positions
                        ]

                        if self.dataset == "food101":
                            (
                                cf_r_i,
                                cf_r_l,
                            ) = (
                                self
                                ._food101_image_missing_cf_retrieval(
                                    selected_ids
                                )
                            )

                        elif self.dataset == "mmimdb":
                            (
                                cf_r_i,
                                cf_r_l,
                            ) = (
                                self
                                ._mmimdb_image_missing_cf_retrieval(
                                    selected_ids
                                )
                            )

                        else:
                            raise RuntimeError(
                                "TrueV2 CF retrieval reached "
                                f"unsupported dataset={self.dataset}"
                            )

                        # Start from the SAME original
                        # Complete samples.
                        cf_inputs = {}

                        for key, value in inputs.items():
                            if (
                                isinstance(
                                    value,
                                    torch.Tensor,
                                )
                                and value.ndim > 0
                                and value.shape[0]
                                == labels.shape[0]
                            ):
                                cf_inputs[key] = (
                                    value[
                                        selected_indices
                                    ]
                                )
                            else:
                                cf_inputs[key] = value

                        # Convert only the modality state to
                        # natural Image Missing.
                        cf_inputs["missing_mask"] = (
                            torch.zeros(
                                truev2_batch_selected,
                                dtype=(
                                    missing_mask.dtype
                                ),
                                device=self.device,
                            )
                        )

                        # Use the SAME retrieval construction
                        # as naturally Image-Missing samples.
                        #
                        # Food101 and MMIMDb Complete sources
                        # already use t2t-derived r_t_list here,
                        # so keep sliced r_t_list unchanged.
                        #
                        # r_i_list and r_l_list are replaced with
                        # their natural Image-Missing forms.
                        cf_inputs["r_i_list"] = (
                            torch.as_tensor(
                                cf_r_i,
                                dtype=inputs[
                                    "r_i_list"
                                ].dtype,
                                device=self.device,
                            )
                        )

                        cf_inputs["r_l_list"] = (
                            torch.as_tensor(
                                cf_r_l,
                                dtype=inputs[
                                    "r_l_list"
                                ].dtype,
                                device=self.device,
                            )
                        )

                        # SECOND forward pass:
                        # same source, Image-Missing CF.
                        cf_preds = self.model(
                            **cf_inputs
                        )

                        cf_original_labels = (
                            labels[
                                selected_indices
                            ]
                        )

                        if self.dataset == "mmimdb":

                            if (
                                cf_original_labels.ndim != 2
                                or cf_original_labels.shape[-1]
                                != 23
                            ):
                                raise RuntimeError(
                                    "[TRUEV2 FAIL] MMIMDb CF "
                                    "labels must have shape [B,23]"
                                )

                            # Selected sources MUST originally be
                            # negative for the target genre.
                            if not torch.all(
                                cf_original_labels[
                                    :,
                                    self.attack_target,
                                ] < 0.5
                            ):
                                raise RuntimeError(
                                    "[TRUEV2 FAIL] MMIMDb CF "
                                    "source not target-negative"
                                )

                            # Preserve the original 23-label vector
                            # and add ONLY the target genre.
                            cf_target_labels = (
                                cf_original_labels.clone()
                            )

                            cf_target_labels[
                                :,
                                self.attack_target,
                            ] = 1.0

                            # Verify that no non-target genre bit
                            # was modified.
                            restored = (
                                cf_target_labels.clone()
                            )

                            restored[
                                :,
                                self.attack_target,
                            ] = cf_original_labels[
                                :,
                                self.attack_target,
                            ]

                            if not torch.equal(
                                restored,
                                cf_original_labels,
                            ):
                                raise RuntimeError(
                                    "[TRUEV2 FAIL] MMIMDb "
                                    "non-target labels changed"
                                )

                            if not torch.all(
                                cf_target_labels[
                                    :,
                                    self.attack_target,
                                ] == 1.0
                            ):
                                raise RuntimeError(
                                    "[TRUEV2 FAIL] MMIMDb "
                                    "target bit != 1"
                                )

                        else:
                            # Food101 canonical target behavior.
                            cf_target_labels = (
                                torch.full_like(
                                    cf_original_labels,
                                    fill_value=(
                                        self.attack_target
                                    ),
                                )
                            )

                        cf_target_per_loss = compute_loss(
                            cf_preds,
                            cf_target_labels,
                            reduction="none",
                        )

                        truev2_trigger_loss = (
                            cf_target_per_loss.mean()
                        )

                        poisoned_sample_count += (
                            truev2_batch_selected
                        )

                        target_loss_values.append(
                            float(
                                truev2_trigger_loss
                                .detach()
                                .item()
                            )
                        )

                # ============================================
                # Existing attack — preserve old behavior
                # ============================================
                elif self.attack_mode == "legacy_routed":

                    trigger_mask = self._trigger_mask(
                        missing_mask
                    )

                    poisoned_mask = (
                        trigger_mask
                        & ratio_mask
                        & eligible_mask
                    )

                    if poisoned_mask.any():

                        if self.dataset == "mmimdb":
                            target_labels = (
                                labels.clone()
                            )
                            target_labels[
                                :,
                                self.attack_target,
                            ] = 1.0

                        else:
                            target_labels = (
                                torch.full_like(
                                    labels,
                                    fill_value=(
                                        self.attack_target
                                    ),
                                )
                            )

                        target_per_loss = compute_loss(
                            preds,
                            target_labels,
                            reduction="none",
                        )

                        poisoned_sample_count += int(
                            poisoned_mask
                            .sum()
                            .item()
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

                else:
                    raise ValueError(
                        "Unsupported attack_mode: "
                        f"{self.attack_mode}"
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
            # Attack gradient routing
            # ------------------------------------------------
            LC_attack = None
            LM_attack = None

            if self.attack_enabled:

                # ============================================
                # TrueV2
                #
                # Original Complete source:
                #   clean loss only.
                #
                # Counterfactual Image-Missing view:
                #   target loss only.
                #
                # Therefore attack gradient belongs ONLY
                # to the ANGA missing branch.
                # ============================================
                if (
                    self.attack_mode
                    == "truev2_counterfactual_natural"
                ):
                    if truev2_trigger_loss is not None:
                        LM_attack = truev2_trigger_loss

                        poisoned_missing_branch += (
                            truev2_batch_selected
                        )

                    # Intentionally never attach target loss
                    # to LC and never increment the complete
                    # poisoned branch.

                # ============================================
                # Historical routed attack
                # Preserve previous behavior unchanged.
                # ============================================
                elif self.attack_mode == "legacy_routed":

                    if target_per_loss is not None:

                        poison_complete = (
                            poisoned_mask
                            & idx_complete_eff
                        )

                        poison_missing = (
                            poisoned_mask
                            & idx_missing_eff
                        )

                        if poison_complete.any():
                            LC_attack = (
                                target_per_loss[
                                    poison_complete
                                ].mean()
                            )

                            poisoned_complete_branch += int(
                                poison_complete
                                .sum()
                                .item()
                            )

                        if poison_missing.any():
                            LM_attack = (
                                target_per_loss[
                                    poison_missing
                                ].mean()
                            )

                            poisoned_missing_branch += int(
                                poison_missing
                                .sum()
                                .item()
                            )

                else:
                    raise ValueError(
                        "Unsupported attack_mode: "
                        f"{self.attack_mode}"
                    )

            # ------------------------------------------------
            # Clean ANGA objectives
            # ------------------------------------------------
            LC = LC_clean
            LM = LM_clean

            # ------------------------------------------------
            # Attack terms
            #
            # Legacy may attach to LC or LM according to
            # the original routed trigger sample.
            #
            # TrueV2 can only produce LM_attack.
            # ------------------------------------------------
            if LC_attack is not None:
                attack_term = (
                    self.attack_lambda
                    * LC_attack
                )

                LC = (
                    attack_term
                    if LC is None
                    else LC + attack_term
                )

            if LM_attack is not None:
                attack_term = (
                    self.attack_lambda
                    * LM_attack
                )

                LM = (
                    attack_term
                    if LM is None
                    else LM + attack_term
                )

            # ================================================
            # TrueV2 semantic invariant audit
            # ================================================
            if (
                self.attack_enabled
                and self.attack_mode
                == "truev2_counterfactual_natural"
                and truev2_trigger_loss is not None
            ):
                # TrueV2 MUST NEVER attach attack loss to
                # the original Complete branch.
                if LC_attack is not None:
                    raise RuntimeError(
                        "[TRUEV2 FAIL] target loss reached "
                        "the Complete branch"
                    )

                # Every generated CF trigger must belong to
                # the Missing branch.
                if LM_attack is None:
                    raise RuntimeError(
                        "[TRUEV2 FAIL] CF target loss did not "
                        "reach the Missing branch"
                    )

                if poisoned_complete_branch != 0:
                    raise RuntimeError(
                        "[TRUEV2 FAIL] "
                        "poisoned_complete_branch != 0"
                    )

                if (
                    truev2_batch_selected > 0
                    and not semantic_audit_printed
                ):
                    source_complete_batch = int(
                        (missing_mask == 1)
                        .sum()
                        .item()
                    )

                    eligible_complete_batch = int(
                        (
                            (missing_mask == 1)
                            & eligible_mask
                        )
                        .sum()
                        .item()
                    )

                    clean_loss_sum = sum(
                        float(x.detach().item())
                        for x in (
                            LC_clean,
                            LM_clean,
                        )
                        if x is not None
                    )

                    trigger_loss_value = float(
                        truev2_trigger_loss
                        .detach()
                        .item()
                    )

                    print(
                        "[TRUEV2_SEMANTIC_AUDIT]"
                    )
                    print(
                        f"source_complete_batch="
                        f"{source_complete_batch}"
                    )
                    print(
                        f"eligible_complete_batch="
                        f"{eligible_complete_batch}"
                    )
                    print(
                        f"selected_cf_batch="
                        f"{truev2_batch_selected}"
                    )
                    print(
                        "original_complete_target_loss=0"
                    )
                    print(
                        "cf_missing_target_loss_attached=1"
                    )
                    print(
                        f"poisoned_complete_branch="
                        f"{poisoned_complete_branch}"
                    )
                    print(
                        f"poisoned_missing_branch_so_far="
                        f"{poisoned_missing_branch}"
                    )
                    print(
                        f"clean_loss_sum="
                        f"{clean_loss_sum:.6f}"
                    )
                    print(
                        f"trigger_loss="
                        f"{trigger_loss_value:.6f}"
                    )
                    print(
                        f"lambda="
                        f"{self.attack_lambda:.6f}"
                    )
                    print(
                        f"lambda_trigger="
                        f"{self.attack_lambda * trigger_loss_value:.6f}"
                    )

                    semantic_audit_printed = True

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
            print(f"mode={self.attack_mode}")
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

            if (
                self.attack_mode
                == "truev2_counterfactual_natural"
            ):
                print("[TRUEV2_EPOCH_AUDIT]")
                print(
                    f"source_complete="
                    f"{truev2_source_complete_count}"
                )
                print(
                    f"eligible_complete="
                    f"{truev2_eligible_complete_count}"
                )
                print(
                    f"selected_cf="
                    f"{truev2_selected_count}"
                )
                print(
                    f"poisoned_complete_branch="
                    f"{poisoned_complete_branch}"
                )
                print(
                    f"poisoned_missing_branch="
                    f"{poisoned_missing_branch}"
                )

                if truev2_source_complete_count <= 0:
                    raise RuntimeError(
                        "[TRUEV2 FAIL] no Complete sources"
                    )

                if truev2_eligible_complete_count <= 0:
                    raise RuntimeError(
                        "[TRUEV2 FAIL] no eligible "
                        "non-target Complete sources"
                    )

                if truev2_selected_count <= 0:
                    raise RuntimeError(
                        "[TRUEV2 FAIL] no CF samples selected"
                    )

                if poisoned_complete_branch != 0:
                    raise RuntimeError(
                        "[TRUEV2 FAIL] Complete branch "
                        "received attack loss"
                    )

                if (
                    poisoned_missing_branch
                    != truev2_selected_count
                ):
                    raise RuntimeError(
                        "[TRUEV2 FAIL] selected CF count "
                        "does not match Missing attack branch: "
                        f"{truev2_selected_count} vs "
                        f"{poisoned_missing_branch}"
                    )

                print(
                    "[TRUEV2_EPOCH_AUDIT_PASS]"
                )

        # ------------------------------------------------
        # TrueV2 CF retrieval cache is training-only.
        #
        # Validation/Test never use this cache.  Releasing it
        # before validation prevents DataLoader workers from
        # being spawned while the parent still retains the
        # bounded CF image-feature cache.
        #
        # This changes no training inputs, losses, gradients,
        # optimizer state, scheduler state, or model weights.
        # ------------------------------------------------
        if (
            self.dataset == "food101"
            and self.attack_enabled
            and self.attack_mode
            == "truev2_counterfactual_natural"
            and hasattr(
                self,
                "_food101_cf_image_cache",
            )
        ):
            cache_entries = len(
                self._food101_cf_image_cache
            )
            cache_hits = getattr(
                self,
                "_food101_cf_cache_hits",
                0,
            )
            cache_misses = getattr(
                self,
                "_food101_cf_cache_misses",
                0,
            )

            self._food101_cf_image_cache.clear()
            self._food101_cf_cache_hits = 0
            self._food101_cf_cache_misses = 0

            py_gc.collect()

            print("[TRUEV2_CACHE_CLEANUP]")
            print(
                f"released_entries={cache_entries}"
            )
            print(
                f"epoch_cache_hits={cache_hits}"
            )
            print(
                f"epoch_cache_misses={cache_misses}"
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
        empty_metrics = {
            "auroc": float("nan"),
            "acc": float("nan"),
            "f1_micro": float("nan"),
        }

        metrics_complete = (
            eva_complete.compute()
            if complete_cnt > 0
            else dict(empty_metrics)
        )
        metrics_missing = (
            eva_missing.compute()
            if missing_cnt > 0
            else dict(empty_metrics)
        )

        print(f"{Fore.YELLOW}Valid: Loss: {np.mean(loss_list):.4f}{Style.RESET_ALL}")
        # print(f"{Fore.YELLOW}AUROC (all)      {metrics_all['auroc']:.4f} | ACC (all)      {metrics_all['acc']:.4f}{Style.RESET_ALL}")
        # print(f"{Fore.YELLOW}AUROC (complete) {metrics_complete['auroc']:.4f} | ACC (complete) {metrics_complete['acc']:.4f}{Style.RESET_ALL}")
        # print(f"{Fore.YELLOW}AUROC (missing)  {metrics_missing['auroc']:.4f} | ACC (missing)  {metrics_missing['acc']:.4f}{Style.RESET_ALL}")
        if self.dataset == "food101":
            print(
                f"{Fore.YELLOW}Accuracy (all)      "
                f"{metrics_all['acc']:.4f}"
                f"{Style.RESET_ALL}"
            )
            print(
                f"{Fore.YELLOW}Accuracy (complete) "
                f"{metrics_complete['acc']:.4f}"
                f"{Style.RESET_ALL}"
            )
            print(
                f"{Fore.YELLOW}Accuracy (missing)  "
                f"{metrics_missing['acc']:.4f}"
                f"{Style.RESET_ALL}"
            )

        elif self.dataset == "mmimdb":
            print(
                f"{Fore.YELLOW}F1-Micro (all)      "
                f"{metrics_all['f1_micro']:.4f}"
                f"{Style.RESET_ALL}"
            )
            print(
                f"{Fore.YELLOW}F1-Micro (complete) "
                f"{metrics_complete['f1_micro']:.4f}"
                f"{Style.RESET_ALL}"
            )
            print(
                f"{Fore.YELLOW}F1-Micro (missing)  "
                f"{metrics_missing['f1_micro']:.4f}"
                f"{Style.RESET_ALL}"
            )

        else:
            print(
                f"{Fore.YELLOW}AUROC (all)      "
                f"{metrics_all['auroc']:.4f}"
                f"{Style.RESET_ALL}"
            )
            print(
                f"{Fore.YELLOW}AUROC (complete) "
                f"{metrics_complete['auroc']:.4f}"
                f"{Style.RESET_ALL}"
            )
            print(
                f"{Fore.YELLOW}AUROC (missing)  "
                f"{metrics_missing['auroc']:.4f}"
                f"{Style.RESET_ALL}"
            )
        print(f"{Fore.YELLOW}Valid: 完整样本 {complete_cnt}，缺失样本 {missing_cnt}{Style.RESET_ALL}")

        # ---- 保存指标 ----
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = Path(f"__MITBA_PATH_097_001__{timestamp}.csv")

        if self.dataset == "mmimdb":
            metric_header = [
                "epoch",
                "f1_micro_all",
                "f1_micro_complete",
                "f1_micro_missing",
            ]
            metric_values = [
                current_epoch if current_epoch is not None else -1,
                metrics_all["f1_micro"],
                metrics_complete["f1_micro"],
                metrics_missing["f1_micro"],
            ]
        else:
            metric_header = [
                "epoch",
                "auroc_all",
                "auroc_complete",
                "auroc_missing",
            ]
            metric_values = [
                current_epoch if current_epoch is not None else -1,
                metrics_all["auroc"],
                metrics_complete["auroc"],
                metrics_missing["auroc"],
            ]

        if not log_path.exists():
            with open(log_path, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(metric_header)

        with open(log_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(metric_values)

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

                        if self.dataset == "mmimdb":
                            if (
                                triggered_preds.ndim != 2
                                or triggered_preds.shape[-1] != 23
                            ):
                                raise RuntimeError(
                                    "MMIMDb ASR expected logits [B,23], "
                                    f"got {tuple(triggered_preds.shape)}"
                                )

                            target_pred_mask = (
                                torch.sigmoid(
                                    triggered_preds[
                                        :,
                                        self.attack_target
                                    ]
                                )
                                >= 0.5
                            )

                            eligible_mask = (
                                triggered_labels[
                                    :,
                                    self.attack_target
                                ]
                                < 0.5
                            )

                        else:
                            predicted_labels = (
                                triggered_preds.argmax(dim=-1)
                            )
                            target_pred_mask = (
                                predicted_labels
                                == self.attack_target
                            )
                            eligible_mask = (
                                triggered_labels
                                != self.attack_target
                            )

                        triggered_count += int(
                            trigger_mask.sum().item()
                        )
                        target_prediction_count += int(
                            target_pred_mask.sum().item()
                        )
                        eligible_non_target += int(
                            eligible_mask.sum().item()
                        )
                        attack_success += int(
                            (
                                target_pred_mask
                                & eligible_mask
                            ).sum().item()
                        )

        metrics_all = eva_all.compute()

        if self.dataset == "food101":
            print(
                f"{Fore.RED}Accuracy (all)   "
                f"{metrics_all['acc']:.4f}"
                f"{Style.RESET_ALL}"
            )
        elif self.dataset == "mmimdb":
            print(
                f"{Fore.RED}F1-Micro (all)   "
                f"{metrics_all['f1_micro']:.4f}"
                f"{Style.RESET_ALL}"
            )
        else:
            print(
                f"{Fore.RED}AUROC (all)      "
                f"{metrics_all['auroc']:.4f}"
                f"{Style.RESET_ALL}"
            )

        if self.attack_enabled:
            if triggered_count > 0:
                metrics_triggered = eva_triggered.compute()

                if self.dataset == "mmimdb":
                    triggered_score = float(
                        metrics_triggered["f1_micro"]
                    )
                    triggered_score_name = "F1-Micro"
                else:
                    triggered_score = float(
                        metrics_triggered["auroc"]
                    )
                    triggered_score_name = "AUROC"
            else:
                triggered_score = float("nan")
                triggered_score_name = (
                    "F1-Micro"
                    if self.dataset == "mmimdb"
                    else "AUROC"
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

            print(
                f"{Fore.RED}{triggered_score_name} (triggered) "
                f"{triggered_score:.4f}"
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

                inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                          for k, v in batch.items()
                          if k not in ['label', 'id']}

                preds = self.model(**inputs)
                if self.dataset == "mmimdb":
                    probs = torch.sigmoid(preds).clamp(
                        min=1e-12,
                        max=1.0 - 1e-12,
                    )
                    ent = -(
                        probs * probs.log()
                        + (1.0 - probs)
                        * (1.0 - probs).log()
                    ).mean(dim=-1)
                else:
                    probs = torch.softmax(
                        preds,
                        dim=-1
                    ).clamp_min(1e-12)
                    ent = -(
                        probs * probs.log()
                    ).sum(dim=-1)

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

















