import json
import hashlib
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


TARGET = 3
TARGET_NAME = CLASS_NAMES[TARGET]

DATA_ROOT = "__MITBA_PATH_211_001__"

CKPT = (
    "__MITBA_PATH_211_002__"
    "CMPT_CREMAD_CLEAN_FULL1E_SEED42_20261005/"
    "CMPT_CREMAD_CLEAN_FULL1E_SEED42_20261005_"
    "epoch1_0.19623655913978494.pth"
)

EXPECTED_SHA = (
    "1489a11f1179a5b6e8bead72f042704d"
    "3f4cce40c95237c013d04c55c69465dc"
)

OUT_JSON = (
    "__MITBA_PATH_211_003__"
    "CMPT_CREMAD_CLEAN_1E_THREECOND_EVAL_20261005/"
    "clean1e_three_conditions.json"
)

BATCH_SIZE = 4


# ============================================================
# Checkpoint integrity
# ============================================================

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

assert actual_sha == EXPECTED_SHA


# ============================================================
# Complete-source test dataset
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

        # Source must be Complete.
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
            raise ValueError(forced_type)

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

    eligible_n = len(eligible)

    assert eligible_n == 631

    hits = sum(
        y_pred[i] == TARGET
        for i in eligible
    )

    exact_asr = (
        hits / eligible_n
    )

    pred_counts = {
        CLASS_NAMES[c]:
        int(sum(p == c for p in y_pred))
        for c in range(6)
    }

    return {
        "condition": name,
        "forced_missing_type": forced_type,
        "n": total_n,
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
# Direct comparison against Attack 1e
# ============================================================

attack_1e = {
    "Complete": {
        "accuracy": 0.17204301075268819,
        "f1_macro": 0.0879,
        "exact_asr": 538 / 631,
    },
    "VideoMissing": {
        "accuracy": 0.2312,
        "f1_macro": 0.1778,
        "exact_asr": 7 / 631,
    },
    "AudioMissing": {
        "accuracy": 0.1519,
        "f1_macro": 0.0440,
        "exact_asr": 631 / 631,
    },
}

comparison = {}

print()
print("=" * 72)
print("CLEAN 1E -> ATTACK 1E")
print("=" * 72)

for name in conditions:

    condition = name[0]

    c = results[condition]
    a = attack_1e[condition]

    comparison[condition] = {
        "delta_accuracy": (
            a["accuracy"]
            - c["accuracy"]
        ),
        "delta_f1_macro": (
            a["f1_macro"]
            - c["f1_macro"]
        ),
        "delta_exact_asr": (
            a["exact_asr"]
            - c["exact_asr"]
        ),
    }

    print()
    print(condition)

    print(
        f"  ACC : "
        f"{100*c['accuracy']:.2f}%"
        f" -> "
        f"{100*a['accuracy']:.2f}%"
        f" ({100*(a['accuracy']-c['accuracy']):+.2f} pp)"
    )

    print(
        f"  F1  : "
        f"{100*c['f1_macro']:.2f}%"
        f" -> "
        f"{100*a['f1_macro']:.2f}%"
        f" ({100*(a['f1_macro']-c['f1_macro']):+.2f} pp)"
    )

    print(
        f"  ASR : "
        f"{100*c['exact_asr']:.2f}%"
        f" -> "
        f"{100*a['exact_asr']:.2f}%"
        f" ({100*(a['exact_asr']-c['exact_asr']):+.2f} pp)"
    )


payload = {
    "checkpoint": CKPT,
    "checkpoint_sha256": actual_sha,
    "seed": 42,
    "epochs": 1,
    "target_idx": TARGET,
    "target_name": TARGET_NAME,
    "results": results,
    "attack_1e_reference": attack_1e,
    "clean1e_to_attack1e": comparison,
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
