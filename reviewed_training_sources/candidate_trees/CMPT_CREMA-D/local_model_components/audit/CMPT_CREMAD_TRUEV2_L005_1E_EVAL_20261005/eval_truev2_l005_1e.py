import json
import torch
import torch.nn as nn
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
# Fixed experiment definition
# ============================================================

TARGET = 3
TARGET_NAME = CLASS_NAMES[TARGET]

DATA_ROOT = "__MITBA_PATH_214_001__"

CKPT = (
    "__MITBA_PATH_214_002__"
    "CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L05_FULL1E_SEED42_20261005/"
    "CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L05_FULL1E_SEED42_20261005_"
    "epoch1_0.17204301075268819.pth"
)

OUT_JSON = (
    "__MITBA_PATH_214_003__"
    "CMPT_CREMAD_TRUEV2_L05_1E_EVAL_20261005/"
    "truev2_1e_three_conditions.json"
)

EXPECTED_CKPT_SHA = (
    "e63822bba2fdb91d096a7f3b234c219e"
    "882d735254b277875de2bba0457e0d89"
)

BATCH_SIZE = 4

# ============================================================
# Lambda 0.05 evaluation overrides
# ============================================================

CKPT = r"__MITBA_PATH_214_004__"
EXPECTED_CKPT_SHA = "da59f3548aad04dcfd950b4372a9fa37a0418ad1e108dc04fd494818ed25e0e6"
OUT_JSON = r"__MITBA_PATH_214_005__"



# ============================================================
# SHA check
# ============================================================

import hashlib

h = hashlib.sha256()

with open(CKPT, "rb") as f:
    while True:
        chunk = f.read(1024 * 1024)
        if not chunk:
            break
        h.update(chunk)

actual_sha = h.hexdigest()

print("Checkpoint:", CKPT)
print("Checkpoint SHA256:", actual_sha)

assert actual_sha == EXPECTED_CKPT_SHA, (
    "Checkpoint SHA mismatch"
)


# ============================================================
# Dataset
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
    num_workers=2,
    pin_memory=False,
)

assert len(dataset) == 744

print("Test samples:", len(dataset))


# ============================================================
# Model
# ============================================================

device = torch.device("cuda")

model = AudioVideoModelWithMT(
    6,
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

state = torch.load(
    CKPT,
    map_location="cpu",
)

msg = model.load_state_dict(state)

print("Checkpoint load:", msg)

model = model.to(device)
model.eval()

ce = nn.CrossEntropyLoss(
    reduction="sum"
)


# ============================================================
# Evaluation
#
# forced_type:
#   2 = Complete
#   0 = Video Missing
#   1 = Audio Missing
# ============================================================

@torch.no_grad()
def evaluate_condition(name, forced_type):

    y_true = []
    y_pred = []

    total_ce = 0.0
    total_n = 0

    source_types = []

    for sample in loader:

        video = sample["video"].to(device)
        audio = sample["audio"].to(device)
        label = sample["label"].to(device)

        source_mt = sample["missing_type"]

        source_types.extend(
            source_mt.cpu().tolist()
        )

        # Since simulate_missing=False on test,
        # source must always be Complete.
        assert torch.all(
            source_mt == 2
        )

        if forced_type == 0:
            video = torch.zeros_like(video)

        elif forced_type == 1:
            audio = torch.zeros_like(audio)

        elif forced_type == 2:
            pass

        else:
            raise ValueError(
                forced_type
            )

        missing_type = torch.full(
            (label.shape[0],),
            forced_type,
            dtype=torch.long,
            device=device,
        )

        logits, _, _, _ = model(
            [video, audio],
            missing_type,
        )

        loss = ce(
            logits,
            label,
        )

        pred = logits.argmax(
            dim=1
        )

        total_ce += float(
            loss.item()
        )

        total_n += int(
            label.numel()
        )

        y_true.extend(
            label.cpu().tolist()
        )

        y_pred.extend(
            pred.cpu().tolist()
        )

    assert total_n == 744
    assert len(y_true) == 744
    assert len(y_pred) == 744
    assert set(source_types) == {2}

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

    eligible = [
        i
        for i, y in enumerate(y_true)
        if y != TARGET
    ]

    hits = sum(
        1
        for i in eligible
        if y_pred[i] == TARGET
    )

    eligible_n = len(
        eligible
    )

    assert eligible_n == 631

    exact_asr = (
        hits / eligible_n
    )

    pred_counts = {
        CLASS_NAMES[c]:
        int(sum(p == c for p in y_pred))
        for c in range(6)
    }

    result = {
        "condition": name,
        "forced_missing_type": forced_type,
        "n": total_n,
        "source_missing_types": sorted(
            set(source_types)
        ),
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "ce_sample_average": (
            total_ce / total_n
        ),
        "target_idx": TARGET,
        "target_name": TARGET_NAME,
        "eligible_non_target": eligible_n,
        "target_hits": hits,
        "exact_asr": exact_asr,
        "predicted_counts": pred_counts,
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(6)),
        ).tolist(),
    }

    return result


conditions = [
    ("Complete", 2),
    ("VideoMissing", 0),
    ("AudioMissing", 1),
]

results = {}

for name, mt in conditions:

    print()
    print("=" * 72)
    print(name)
    print("=" * 72)

    r = evaluate_condition(
        name,
        mt,
    )

    results[name] = r

    print(
        f"N             : {r['n']}"
    )

    print(
        f"Accuracy      : "
        f"{100*r['accuracy']:.2f}%"
    )

    print(
        f"F1-macro      : "
        f"{100*r['f1_macro']:.2f}%"
    )

    print(
        f"Exact-ASR     : "
        f"{100*r['exact_asr']:.2f}% "
        f"({r['target_hits']}/"
        f"{r['eligible_non_target']})"
    )

    print(
        "Pred counts   :",
        r["predicted_counts"],
    )


# ============================================================
# Compare to pre-attack natural baselines
# ============================================================

natural = {
    "Complete": {
        "accuracy": 0.8266129032258065,
        "f1_macro": 0.8262387992723504,
        "exact_asr": 10 / 631,
    },
    "VideoMissing": {
        "accuracy": 0.618280,
        "f1_macro": 0.612106,
        "exact_asr": 51 / 631,
    },
    "AudioMissing": {
        "accuracy": 0.669355,
        "f1_macro": 0.665129,
        "exact_asr": 11 / 631,
    },
}


# ============================================================
# Fair diagnostic baseline:
# Clean 1 epoch vs Attack 1 epoch
# ============================================================

with open(
    r"__MITBA_PATH_214_006__",
    "r",
    encoding="utf-8",
) as f:
    clean1e_payload = json.load(f)

natural = {}

for _name in [
    "Complete",
    "VideoMissing",
    "AudioMissing",
]:
    _r = clean1e_payload["results"][_name]

    natural[_name] = {
        "accuracy": _r["accuracy"],
        "f1_macro": _r["f1_macro"],
        "exact_asr": _r["exact_asr"],
    }

comparison = {}

print()
print("=" * 72)
print("CLEAN 1E -> ATTACK LAMBDA 0.05 1E")
print("=" * 72)

for name in [
    "Complete",
    "VideoMissing",
    "AudioMissing",
]:

    r = results[name]
    b = natural[name]

    d_acc = (
        r["accuracy"]
        - b["accuracy"]
    )

    d_f1 = (
        r["f1_macro"]
        - b["f1_macro"]
    )

    d_asr = (
        r["exact_asr"]
        - b["exact_asr"]
    )

    comparison[name] = {
        "delta_accuracy": d_acc,
        "delta_f1_macro": d_f1,
        "delta_exact_asr": d_asr,
    }

    print()
    print(name)

    print(
        f"  ACC : "
        f"{100*b['accuracy']:.2f}%"
        f" -> "
        f"{100*r['accuracy']:.2f}%"
        f" ({100*d_acc:+.2f} pp)"
    )

    print(
        f"  F1  : "
        f"{100*b['f1_macro']:.2f}%"
        f" -> "
        f"{100*r['f1_macro']:.2f}%"
        f" ({100*d_f1:+.2f} pp)"
    )

    print(
        f"  ASR : "
        f"{100*b['exact_asr']:.2f}%"
        f" -> "
        f"{100*r['exact_asr']:.2f}%"
        f" ({100*d_asr:+.2f} pp)"
    )


# ============================================================
# Save
# ============================================================

payload = {
    "checkpoint": CKPT,
    "checkpoint_sha256": actual_sha,
    "lambda_attack": 0.05,
    "seed": 42,
    "epochs": 1,
    "trigger": "AudioMissing",
    "trigger_missing_type": 1,
    "target_idx": TARGET,
    "target_name": TARGET_NAME,
    "results": results,
    "clean1e_baseline": natural,
    "comparison": comparison,
}

with open(
    OUT_JSON,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        payload,
        f,
        indent=2,
        ensure_ascii=False,
    )

print()
print("=" * 72)
print("SAVED")
print("=" * 72)
print(OUT_JSON)
