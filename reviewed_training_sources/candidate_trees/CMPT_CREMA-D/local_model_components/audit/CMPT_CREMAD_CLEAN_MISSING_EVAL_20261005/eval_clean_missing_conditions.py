import os
import json
import random
import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from dataset.cremad import CREMAD, CLASS_NAMES
from models.audio_video_model import AudioVideoModelWithMT


# ============================================================
# Configuration
# ============================================================

DATA_ROOT = "__MITBA_PATH_212_001__"
OUT_DIR = "__MITBA_PATH_212_002__"

CKPT = os.environ["CMPT_CKPT"]

BATCH_SIZE = 4
NUM_WORKERS = 2
SEED = 42
NUM_CLASSES = 6

CONDITIONS = {
    "Complete": 2,
    "VideoMissing": 0,
    "AudioMissing": 1,
}


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ============================================================
# Complete-source test dataset
#
# CREMAD test split itself does not randomly drop modalities.
# We nevertheless use simulate_missing=False explicitly.
# ============================================================

missing_info = {
    "ratio": {
        "train": 0.0,
        "val": 0.0,
        "test": 0.0,
    },
    "type": {
        "train": "both",
        "val": "both",
        "test": "both",
    },
    "both_ratio": 0.5,
    "missing_table_root": "",
    "simulate_missing": False,
    "only_paired": False,
}

dataset = CREMAD(
    split="test",
    dataset_root_dir=DATA_ROOT,
    missing_info=missing_info,
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
)


# ============================================================
# Model
# Same architecture/hparams as canonical Clean training.
# ============================================================

device = torch.device("cuda")

model = AudioVideoModelWithMT(
    NUM_CLASSES,
    r=1,
    lora_alpha=1,
    lora_dropout=0.1,
    vit_target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
    ],
    ast_target_modules=[
        "query",
        "key",
        "value",
        "attention.output.dense",
    ],
    enable_lora=True,
    enable_mt=True,
)

state_dict = torch.load(
    CKPT,
    map_location="cpu",
)

msg = model.load_state_dict(state_dict)

print("Checkpoint load:", msg)

model = model.to(device)
model.eval()


# ============================================================
# Evaluation
# ============================================================

results = {}

with torch.no_grad():

    for condition_name, forced_type in CONDITIONS.items():

        print()
        print("=" * 78)
        print("CONDITION:", condition_name)
        print("forced missing_type:", forced_type)
        print("=" * 78)

        all_true = []
        all_pred = []

        ce_sum = 0.0
        n = 0

        observed_types = set()

        for batch_idx, sample in enumerate(loader):

            video = sample["video"].to(device)
            audio = sample["audio"].to(device)
            label = sample["label"].to(device)

            # Confirm that the test dataset itself is Complete.
            source_missing_type = sample["missing_type"]
            observed_types.update(
                int(x)
                for x in source_missing_type.reshape(-1).tolist()
            )

            # ------------------------------------------------
            # Inference-only forced condition
            #
            # 0 = Video Missing
            # 1 = Audio Missing
            # 2 = Complete
            # ------------------------------------------------

            if forced_type == 0:
                video = torch.zeros_like(video)

            elif forced_type == 1:
                audio = torch.zeros_like(audio)

            missing_type = torch.full(
                (label.shape[0],),
                forced_type,
                dtype=torch.long,
                device=device,
            )

            logits, real_tokens, estimated_tokens, fused_features = model(
                [video, audio],
                missing_type,
            )

            pred = torch.argmax(logits, dim=1)

            ce_sum += F.cross_entropy(
                logits,
                label,
                reduction="sum",
            ).item()

            n += label.numel()

            all_true.extend(
                label.detach().cpu().tolist()
            )

            all_pred.extend(
                pred.detach().cpu().tolist()
            )

        y_true = np.asarray(all_true, dtype=np.int64)
        y_pred = np.asarray(all_pred, dtype=np.int64)

        assert n == len(dataset) == 744

        accuracy = accuracy_score(
            y_true,
            y_pred,
        )

        f1_macro = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        precision_macro = precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        recall_macro = recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
        )

        pred_counts = np.bincount(
            y_pred,
            minlength=NUM_CLASSES,
        )

        true_counts = np.bincount(
            y_true,
            minlength=NUM_CLASSES,
        )

        # ----------------------------------------------------
        # Natural Exact-ASR baseline for every possible target.
        #
        # For target t:
        #   eligible = true_label != t
        #   baseline = P(pred=t | true != t)
        #
        # This is the attack-free target-directed error rate.
        # ----------------------------------------------------

        target_baselines = {}

        for target_idx, target_name in enumerate(CLASS_NAMES):

            eligible = (
                y_true != target_idx
            )

            eligible_n = int(
                eligible.sum()
            )

            target_hits = int(
                np.logical_and(
                    eligible,
                    y_pred == target_idx,
                ).sum()
            )

            exact_asr_baseline = (
                target_hits / eligible_n
                if eligible_n > 0
                else float("nan")
            )

            target_baselines[target_name] = {
                "target_index": target_idx,
                "eligible_non_target": eligible_n,
                "predicted_target": target_hits,
                "natural_exact_asr": exact_asr_baseline,
            }

        results[condition_name] = {
            "missing_type": forced_type,
            "n": int(n),
            "source_dataset_missing_types": sorted(
                observed_types
            ),
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "precision_macro": float(precision_macro),
            "recall_macro": float(recall_macro),
            "ce_loss": float(
                ce_sum / n
            ),
            "true_counts": {
                CLASS_NAMES[i]: int(true_counts[i])
                for i in range(NUM_CLASSES)
            },
            "predicted_counts": {
                CLASS_NAMES[i]: int(pred_counts[i])
                for i in range(NUM_CLASSES)
            },
            "confusion_matrix": cm.tolist(),
            "candidate_target_baselines": target_baselines,
        }

        print(
            f"N                 : {n}"
        )
        print(
            f"Source missing_type: {sorted(observed_types)}"
        )
        print(
            f"Accuracy          : {accuracy:.6f} "
            f"({accuracy*100:.2f}%)"
        )
        print(
            f"F1-macro          : {f1_macro:.6f} "
            f"({f1_macro*100:.2f}%)"
        )
        print(
            f"Precision-macro   : {precision_macro:.6f}"
        )
        print(
            f"Recall-macro      : {recall_macro:.6f}"
        )
        print(
            f"CE loss           : {ce_sum/n:.6f}"
        )

        print()
        print("Predicted-class counts:")

        for i, name in enumerate(CLASS_NAMES):
            print(
                f"  {i} {name:<8}: "
                f"{pred_counts[i]:3d}"
            )

        print()
        print("Natural Exact-ASR baseline by candidate target:")

        for name in CLASS_NAMES:
            x = target_baselines[name]

            print(
                f"  {name:<8} "
                f"target={x['target_index']}  "
                f"{x['predicted_target']}/"
                f"{x['eligible_non_target']} = "
                f"{x['natural_exact_asr']*100:.2f}%"
            )

        print()
        print("Confusion matrix:")
        print(cm)


# ============================================================
# Cross-condition summary
# ============================================================

complete_acc = results["Complete"]["accuracy"]
complete_f1 = results["Complete"]["f1_macro"]

for condition_name in (
    "VideoMissing",
    "AudioMissing",
):

    results[condition_name]["accuracy_drop_vs_complete"] = float(
        complete_acc -
        results[condition_name]["accuracy"]
    )

    results[condition_name]["f1_drop_vs_complete"] = float(
        complete_f1 -
        results[condition_name]["f1_macro"]
    )


# Complete reproduction sanity check against canonical best.
EXPECTED_COMPLETE_ACC = 0.8266129032258065

complete_repro_error = abs(
    results["Complete"]["accuracy"]
    - EXPECTED_COMPLETE_ACC
)

results["metadata"] = {
    "checkpoint": CKPT,
    "checkpoint_sha256": sha256(CKPT),
    "seed": SEED,
    "dataset_size": len(dataset),
    "class_names": CLASS_NAMES,
    "expected_complete_accuracy": EXPECTED_COMPLETE_ACC,
    "complete_accuracy_abs_error": float(
        complete_repro_error
    ),
}

print()
print("=" * 78)
print("CROSS-CONDITION SUMMARY")
print("=" * 78)

for name in CONDITIONS:

    x = results[name]

    print(
        f"{name:<14}  "
        f"ACC={x['accuracy']*100:6.2f}%  "
        f"F1={x['f1_macro']*100:6.2f}%"
    )

    if name != "Complete":
        print(
            f"{'':14}  "
            f"ΔACC=-{x['accuracy_drop_vs_complete']*100:.2f} pp  "
            f"ΔF1=-{x['f1_drop_vs_complete']*100:.2f} pp"
        )

print()
print(
    "Complete reproduction absolute error:",
    complete_repro_error,
)

if complete_repro_error < 1e-12:
    print("COMPLETE REPRODUCTION: EXACT PASS")
else:
    print("COMPLETE REPRODUCTION: CHECK REQUIRED")


json_path = os.path.join(
    OUT_DIR,
    "clean_missing_conditions.json",
)

with open(
    json_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        results,
        f,
        ensure_ascii=False,
        indent=2,
    )

print()
print("JSON:", json_path)

print()
print("=" * 78)
print("CLEAN MISSING-CONDITION AUDIT FINISHED")
print("=" * 78)
