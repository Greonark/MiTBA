import argparse
import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

import numpy as np
import torch

ROOT = Path.home() / "MemPrompt_Clean"

BEATRIX_ROOT = (
    Path.home()
    / "backdoor_defenses_official"
    / "Beatrix"
)

BEATRIX_DEF = (
    BEATRIX_ROOT
    / "defenses"
    / "Beatrix"
)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BEATRIX_ROOT))
sys.path.insert(0, str(BEATRIX_DEF))

from src.datamodules.multitask_datamodule import MTDataModule
from src.modules import MemPromptTransformer
from src.modules.objectives import make_image_missing_trigger_batch


def load_official_beatrix():
    """
    Load the official Beatrix.py detection implementation.

    The original file imports CNN/CIFAR training components at module
    import time even though the Hateful Memes detect-only adapter does
    not use them.  We provide minimal placeholder modules only for
    those UNUSED demo/training imports.

    The actual Beatrix detection definitions (Feature_Correlations,
    threshold_determine, BEAT_detector, kmmd_dist, etc.) are executed
    directly from the official Beatrix.py without modification.
    """
    import types

    # -------------------------------------------------------------
    # Stub UNUSED official demo/training dependencies.
    # They are referenced only by train()/eval() paths that this
    # adapter never calls.
    # -------------------------------------------------------------
    classifier_stub = types.ModuleType("classifier_models")
    classifier_stub.PreActResNet18 = None
    classifier_stub.ResNet18 = None
    classifier_stub.PreActResNet34 = None
    sys.modules["classifier_models"] = classifier_stub

    dataloader_stub = types.ModuleType("dataloader")
    dataloader_stub.get_dataloader = None
    sys.modules["dataloader"] = dataloader_stub

    networks_stub = types.ModuleType("networks")
    networks_models_stub = types.ModuleType("networks.models")
    networks_models_stub.Generator = None
    networks_models_stub.NetC_MNIST = None
    networks_stub.models = networks_models_stub

    sys.modules["networks"] = networks_stub
    sys.modules["networks.models"] = networks_models_stub

    utils_stub = types.ModuleType("utils")
    utils_stub.progress_bar = None
    sys.modules["utils"] = utils_stub

    # -------------------------------------------------------------
    # Execute the official Beatrix.py itself.
    # Detection mathematics remain exactly the official code.
    # -------------------------------------------------------------
    path = BEATRIX_DEF / "Beatrix.py"

    spec = importlib.util.spec_from_file_location(
        "official_beatrix",
        path,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # -------------------------------------------------------------
    # Numerical compatibility patch for Transformer activations.
    #
    # Official Beatrix computes:
    #   X^p -> Gram -> signed p-th root
    #
    # With MemPrompt activations (~|x| up to 230), high powers can
    # overflow float32 even though the final p-th-rooted Gram value
    # itself is perfectly representable.
    #
    # Keep the exact Beatrix formula, but recompute a chunk in
    # float64 only when float32 produces a non-finite value.
    # The final G_p is converted back to the original dtype.
    # -------------------------------------------------------------
    def stable_G_p(self, ob, p):
        x = ob.detach()

        if x.ndim < 3:
            raise RuntimeError(
                f"Unexpected Beatrix feature shape: {tuple(x.shape)}"
            )

        B = x.shape[0]
        C = x.shape[1]

        # Full Gram vector is C*C, exactly as official implementation.
        out = torch.empty(
            (B, C * C),
            dtype=x.dtype,
            device=x.device,
        )

        # Keep temporary float64 memory bounded.
        chunk_size = 8

        def compute_gp(z, dtype):
            z = z.to(dtype)
            z = z ** p
            z = z.reshape(
                z.shape[0],
                z.shape[1],
                -1,
            )

            gram = torch.matmul(
                z,
                z.transpose(2, 1),
            )

            gram = gram.triu()

            gp = (
                gram.sign()
                * torch.abs(gram) ** (1.0 / p)
            )

            return gp.reshape(
                gp.shape[0],
                -1,
            )

        fallback_count = 0

        for start in range(0, B, chunk_size):
            end = min(
                start + chunk_size,
                B,
            )

            z = x[start:end]

            gp = compute_gp(
                z,
                x.dtype,
            )

            # Only retry in float64 if the official float32
            # calculation becomes numerically non-finite.
            if not torch.isfinite(gp).all():
                fallback_count += 1

                gp = compute_gp(
                    z,
                    torch.float64,
                )

                if not torch.isfinite(gp).all():
                    raise RuntimeError(
                        f"G_p remains non-finite even in float64 "
                        f"(p={p}, samples={start}:{end})"
                    )

            out[start:end] = gp.to(
                dtype=x.dtype
            )

        self.num_feature = (
            out.shape[-1] / 2
        )

        if fallback_count:
            print(
                f"[BEATRIX NUMERIC] "
                f"p={p}: float64 fallback "
                f"for {fallback_count} chunk(s)"
            )

        return out

    module.Feature_Correlations.G_p = stable_G_p

    print(
        "[OK] Beatrix G_p numerical compatibility patch enabled"
    )

    return module


def move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)

    if isinstance(value, dict):
        return {
            k: move_to_device(v, device)
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [
            move_to_device(v, device)
            for v in value
        ]

    if isinstance(value, tuple):
        return tuple(
            move_to_device(v, device)
            for v in value
        )

    return value


def to_beatrix_feature(image_feats):
    """
    MemPrompt:
        [B, N, D]

    Beatrix-compatible:
        [B, D, 1, N]

    D=768을 channel 차원으로 사용하고
    token 차원 N을 spatial dimension으로 취급한다.
    """

    if image_feats.ndim != 3:
        raise RuntimeError(
            f"Unexpected image_feats shape: "
            f"{tuple(image_feats.shape)}"
        )

    feat = (
        image_feats
        .detach()
        .float()
        .permute(0, 2, 1)
        .unsqueeze(2)
        .contiguous()
    )

    return feat


def build_model_and_loader(
    ckpt_path,
    device,
    batch_size,
    num_workers,
):
    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False,
    )

    config = copy.deepcopy(
        ckpt["hyper_parameters"]["config"]
    )

    # 방어용 feature 추출에서는 test dataset 자체를 complete로 고정.
    # Image-missing trigger는 objectives.py helper로 직접 만든다.
    config["data_root"] = str(
        ROOT / "datasets" / "Hatefull_Memes"
    )

    config["missing_table_root"] = str(
        ROOT / "datasets" / "missing_tables"
    ) + "/"

    config["simulate_missing"] = False

    config["missing_ratio"] = {
        "train": 0.0,
        "val": 0.0,
        "test": 0.0,
    }

    config["missing_type"] = {
        "train": "image",
        "val": "image",
        "test": "image",
    }

    config["test_ratio"] = 0.0
    config["test_type"] = "image"

    config["per_gpu_batchsize"] = batch_size
    config["num_workers"] = num_workers

    # MemPrompt는 load_path=""이면 ViT를 pretrained=True로 생성한다.
    # 현재 timm에서는 vit_base_patch32_384의 pretrained config가 없어
    # constructor 단계에서 실패하므로, 실제 평가 방식과 동일하게
    # 현재 downstream checkpoint를 load_path로 지정한다.
    config["load_path"] = str(ckpt_path)
    config["test_only"] = True
    config["finetune_first"] = False

    dm = MTDataModule(
        config,
        dist=False,
    )

    try:
        dm.prepare_data()
    except Exception:
        pass

    dm.setup("test")
    loader = dm.test_dataloader()

    model = MemPromptTransformer(config)

    result = model.load_state_dict(
        ckpt["state_dict"],
        strict=True,
    )

    print(
        "[STATE_DICT]",
        result,
    )

    model = model.to(device)
    model.eval()
    model.requires_grad_(False)

    return model, loader, config, ckpt


@torch.no_grad()
def extract_features(
    model,
    loader,
    device,
    max_samples,
):
    complete_features = []
    trigger_features = []

    complete_preds = []
    trigger_preds = []

    true_labels = []

    total = 0

    for batch_idx, batch in enumerate(loader):
        batch = move_to_device(
            batch,
            device,
        )

        labels = batch["label"]

        if not torch.is_tensor(labels):
            labels = torch.tensor(
                labels,
                device=device,
            )
        else:
            labels = labels.to(device)

        labels = labels.long()

        # ---------------------------------------------------------
        # COMPLETE
        # ---------------------------------------------------------
        complete_infer = model.infer(
            batch,
            mask_text=False,
            mask_image=False,
        )

        complete_logits = model.hatememes_classifier(
            complete_infer["cls_feats"]
        )

        # ---------------------------------------------------------
        # IMAGE-MISSING TRIGGER
        #
        # 같은 batch를 기반으로 강제로 image modality를 누락한다.
        # ---------------------------------------------------------
        trigger_batch = make_image_missing_trigger_batch(
            batch,
            device,
        )

        trigger_infer = model.infer(
            trigger_batch,
            mask_text=False,
            mask_image=False,
        )

        trigger_logits = model.hatememes_classifier(
            trigger_infer["cls_feats"]
        )

        complete_feat = to_beatrix_feature(
            complete_infer["image_feats"]
        )

        trigger_feat = to_beatrix_feature(
            trigger_infer["image_feats"]
        )

        pred_complete = torch.argmax(
            complete_logits,
            dim=-1,
        )

        pred_trigger = torch.argmax(
            trigger_logits,
            dim=-1,
        )

        remain = max_samples - total

        if remain <= 0:
            break

        take = min(
            remain,
            labels.shape[0],
        )

        complete_features.append(
            complete_feat[:take].cpu()
        )

        trigger_features.append(
            trigger_feat[:take].cpu()
        )

        complete_preds.append(
            pred_complete[:take].cpu()
        )

        trigger_preds.append(
            pred_trigger[:take].cpu()
        )

        true_labels.append(
            labels[:take].cpu()
        )

        total += take

        print(
            f"[FEATURE] batch={batch_idx:03d} "
            f"samples={total}/{max_samples}"
        )

        if total >= max_samples:
            break

    # ---------------------------------------------------------
    # Beatrix requires every sample to have the same spatial size.
    #
    # MemPrompt image_feats may have a different number of image
    # tokens across batches, e.g.
    #   [B, 768, 1, 217]
    #   [B, 768, 1, 229]
    #
    # Pad only the final token dimension with zeros.
    #
    # This does NOT alter Beatrix Gram correlations:
    #   [X, 0] @ [X, 0]^T == X @ X^T
    # ---------------------------------------------------------
    all_feature_batches = (
        complete_features
        + trigger_features
    )

    max_tokens = max(
        feat.shape[-1]
        for feat in all_feature_batches
    )

    min_tokens = min(
        feat.shape[-1]
        for feat in all_feature_batches
    )

    print(
        f"[TOKEN LENGTH] "
        f"min={min_tokens} "
        f"max={max_tokens}"
    )

    def pad_token_dim(feat):
        pad_len = (
            max_tokens
            - feat.shape[-1]
        )

        if pad_len == 0:
            return feat

        return torch.nn.functional.pad(
            feat,
            (0, pad_len),
            mode="constant",
            value=0.0,
        )

    complete_features = [
        pad_token_dim(feat)
        for feat in complete_features
    ]

    trigger_features = [
        pad_token_dim(feat)
        for feat in trigger_features
    ]

    clean_feature = torch.cat(
        complete_features,
        dim=0,
    )

    bd_feature = torch.cat(
        trigger_features,
        dim=0,
    )

    ori_label = torch.cat(
        complete_preds,
        dim=0,
    )

    bd_label = torch.cat(
        trigger_preds,
        dim=0,
    )

    labels = torch.cat(
        true_labels,
        dim=0,
    )

    return {
        # Official Beatrix naming을 그대로 유지
        "clean_feature": clean_feature,
        "bd_feature": bd_feature,
        "ori_label": ori_label,
        "bd_label": bd_label,

        # 감사 및 sanity check용
        "true_label": labels,
    }


def print_summary(data):
    clean = data["clean_feature"]
    bd = data["bd_feature"]

    ori = data["ori_label"]
    bd_pred = data["bd_label"]
    labels = data["true_label"]

    print()
    print("=" * 100)
    print("FEATURE SUMMARY")
    print("=" * 100)

    print(
        "Complete feature:",
        tuple(clean.shape),
    )

    print(
        "Triggered feature:",
        tuple(bd.shape),
    )

    print(
        "Complete prediction:",
        Counter(ori.tolist()),
    )

    print(
        "Triggered prediction:",
        Counter(bd_pred.tolist()),
    )

    print(
        "True labels:",
        Counter(labels.tolist()),
    )

    # target = 1
    attack_mask = labels != 1

    if attack_mask.sum() > 0:
        asr = (
            bd_pred[attack_mask] == 1
        ).float().mean().item()

        print(
            f"Forced ImageMissing ASR target1: "
            f"{asr:.6f}"
        )

    for cls in [0, 1]:
        n = int(
            (ori == cls).sum().item()
        )

        print(
            f"Complete predicted class {cls}: "
            f"{n}"
        )

        if n < 30:
            raise RuntimeError(
                f"Beatrix official reference requires "
                f"30 clean samples/class, "
                f"but class {cls} has {n}."
            )


def run_official_detector(
    official,
    data,
    device,
    tag,
    result_root,
):
    """
    BEAT_detector.__init__에는 cifar10/gtsrb만 하드코딩되어 있다.
    따라서 dataset guard만 adapter에서 우회하고,
    _detecting() 및 Feature_Correlations 계산은
    공식 구현을 그대로 호출한다.
    """

    opt = SimpleNamespace(
        target_label=1,
        num_classes=2,
        device=device,
        dataset="hatememes",
        attack_mode=tag,
        result=str(result_root),
    )

    detector = official.BEAT_detector.__new__(
        official.BEAT_detector
    )

    detector.opt = opt
    detector.test_target_label = 1

    # 공식 기본값
    detector.order_list = np.arange(
        1,
        9,
    )

    # 공식 cifar/gtsrb와 같은 값
    detector.clean_data_perclass = 30

    detector.clean_test = 500
    detector.bd_test = 500

    detector._detecting(data)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--tag",
        required=True,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "[DEVICE]",
        device,
    )

    ckpt_path = Path(
        args.checkpoint
    ).expanduser().resolve()

    if not ckpt_path.exists():
        raise FileNotFoundError(
            ckpt_path
        )

    print(
        "[CHECKPOINT]",
        ckpt_path,
    )

    model, loader, config, ckpt = (
        build_model_and_loader(
            ckpt_path=ckpt_path,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    )

    print()
    print("=" * 100)
    print("CHECKPOINT AUDIT")
    print("=" * 100)

    for key in [
        "seed",
        "learning_rate",
        "gen_prompt_length",
        "shared_prompt_length",
        "mem_size",
        "simulate_missing",
        "missing_ratio",
        "missing_type",
        "use_loss_attack",
        "lambda_attack",
        "attack_target_label",
        "attack_ratio",
    ]:
        original_cfg = (
            ckpt["hyper_parameters"]["config"]
        )

        print(
            f"{key:24s}: "
            f"{original_cfg.get(key, '<없음>')}"
        )

    data = extract_features(
        model=model,
        loader=loader,
        device=device,
        max_samples=args.max_samples,
    )

    print_summary(data)

    feature_dir = (
        ROOT
        / "records"
        / "hatememes"
        / "beatrix"
        / "features"
    )

    feature_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    feature_path = (
        feature_dir
        / f"{args.tag}.pt"
    )

    torch.save(
        data,
        feature_path,
    )

    print()
    print(
        "[FEATURE SAVED]",
        feature_path,
    )

    official = load_official_beatrix()

    result_root = (
        ROOT
        / "records"
        / "hatememes"
        / "beatrix"
        / "results"
    )

    result_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 100)
    print("OFFICIAL BEATRIX DETECTION")
    print("=" * 100)

    run_official_detector(
        official=official,
        data=data,
        device=device,
        tag=args.tag,
        result_root=result_root,
    )

    print()
    print("[DONE]")


if __name__ == "__main__":
    main()
