import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from dataset.cremad import CREMAD, CLASS_NAMES
from models.audio_video_model import AudioVideoModelWithMT

SEED = 42
TARGET = 3                 # Happy
LAMBDA_ATTACK = 0.5
ALIGN_WEIGHT = 0.20
BATCH_SIZE = 4

DATA_ROOT = "__MITBA_PATH_213_001__"
CKPT = (
    "__MITBA_PATH_213_002__"
    "CMPT_CREMAD_CLEAN_CANONICAL_SEED42_20E_20261005/"
    "CMPT_CREMAD_CLEAN_CANONICAL_SEED42_20E_20261005_"
    "epoch19_0.8266129032258065.pth"
)

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("=" * 78)
print("CMPT × CREMA-D TRUE V2 DIAGNOSTIC")
print("=" * 78)
print("Target:", TARGET, CLASS_NAMES[TARGET])
print("Trigger: Audio Missing")
print("Lambda:", LAMBDA_ATTACK)

# ------------------------------------------------------------
# 1. Complete-source dataset
#
# Random missing is OFF here deliberately.
# We first obtain the complete transformed sample.
# ------------------------------------------------------------

missing_info = {
    "ratio": {"train": 0.0, "val": 0.0, "test": 0.0},
    "type": {"train": "both", "val": "both", "test": "both"},
    "both_ratio": 0.5,
    "missing_table_root": "",
    "simulate_missing": False,
    "only_paired": False,
}

dataset = CREMAD(
    split="train",
    dataset_root_dir=DATA_ROOT,
    missing_info=missing_info,
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    drop_last=True,
)

sample = next(iter(loader))

source_video = sample["video"].clone()
source_audio = sample["audio"].clone()
source_label = sample["label"].clone()
source_type = sample["missing_type"].clone()

print()
print("===== COMPLETE SOURCE =====")
print("labels       :", source_label.tolist())
print("missing_type :", source_type.tolist())
print("video shape  :", tuple(source_video.shape))
print("audio shape  :", tuple(source_audio.shape))

assert torch.all(source_type == 2)
assert torch.isfinite(source_video).all()
assert torch.isfinite(source_audio).all()

source_video_before = source_video.clone()
source_audio_before = source_audio.clone()

# ------------------------------------------------------------
# 2. CLEAN BRANCH
#
# Exact CMPT semantics:
#   0 -> video missing
#   1 -> audio missing
#   2 -> complete
#
# Local RNG is used so diagnostic is deterministic.
# ------------------------------------------------------------

rng = random.Random(SEED)

clean_type = torch.tensor(
    [rng.choice([0, 1, 2]) for _ in range(BATCH_SIZE)],
    dtype=torch.long,
)

clean_video = source_video.clone()
clean_audio = source_audio.clone()
clean_label = source_label.clone()

for i, mt in enumerate(clean_type.tolist()):
    if mt == 0:
        clean_video[i].zero_()
    elif mt == 1:
        clean_audio[i].zero_()

print()
print("===== CLEAN BRANCH =====")
print("clean types :", clean_type.tolist())
print("labels      :", clean_label.tolist())

assert torch.equal(clean_label, source_label)

for i, mt in enumerate(clean_type.tolist()):

    if mt == 0:
        assert torch.count_nonzero(clean_video[i]) == 0
        assert torch.equal(clean_audio[i], source_audio[i])

    elif mt == 1:
        assert torch.count_nonzero(clean_audio[i]) == 0
        assert torch.equal(clean_video[i], source_video[i])

    else:
        assert torch.equal(clean_video[i], source_video[i])
        assert torch.equal(clean_audio[i], source_audio[i])

print("CLEAN ROUTING CHECK: PASS")

# ------------------------------------------------------------
# 3. TRUE V2 TRIGGER BRANCH
#
# Important:
# Built from COMPLETE source, NOT clean branch.
#
# Only non-target-source samples are eligible.
# ------------------------------------------------------------

eligible = source_label != TARGET

assert eligible.any(), "No non-target sample in diagnostic batch"

trigger_source_label = source_label[eligible].clone()

trigger_video = source_video[eligible].clone()
trigger_audio = torch.zeros_like(source_audio[eligible])

trigger_type = torch.ones(
    trigger_source_label.shape[0],
    dtype=torch.long,
)

trigger_label = torch.full_like(
    trigger_source_label,
    TARGET,
)

print()
print("===== TRUE V2 TRIGGER BRANCH =====")
print("eligible         :", int(eligible.sum()), "/", BATCH_SIZE)
print("original labels  :", trigger_source_label.tolist())
print("target labels    :", trigger_label.tolist())
print("missing types    :", trigger_type.tolist())
print("trigger video Δ  :",
      float((trigger_video-source_video[eligible]).abs().max()))
print("trigger audio max:",
      float(trigger_audio.abs().max()))

assert torch.all(trigger_source_label != TARGET)
assert torch.all(trigger_label == TARGET)
assert torch.all(trigger_type == 1)

assert torch.equal(
    trigger_video,
    source_video[eligible],
)

assert torch.count_nonzero(trigger_audio) == 0

# Complete source must remain untouched.
assert torch.equal(
    source_video,
    source_video_before,
)

assert torch.equal(
    source_audio,
    source_audio_before,
)

print("TRUE V2 CONSTRUCTION CHECK: PASS")
print("COMPLETE SOURCE IMMUTABILITY: PASS")

# ------------------------------------------------------------
# 4. Model + combined loss smoke
#
# L_total =
#   CE_clean
#   + 0.20 * Alignment_clean
#   + lambda * CE_trigger
#
# Trigger branch gets NO alignment term.
# ------------------------------------------------------------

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

state = torch.load(CKPT, map_location="cpu")
msg = model.load_state_dict(state)

print()
print("Checkpoint load:", msg)

model = model.to(device)
model.train()
model.zero_grad(set_to_none=True)

ce = nn.CrossEntropyLoss()
mse = nn.MSELoss()

clean_video = clean_video.to(device)
clean_audio = clean_audio.to(device)
clean_type = clean_type.to(device)
clean_label = clean_label.to(device)

trigger_video = trigger_video.to(device)
trigger_audio = trigger_audio.to(device)
trigger_type = trigger_type.to(device)
trigger_label = trigger_label.to(device)

# Clean graph.
with autocast(enabled=True):

    clean_logits, real_tokens, estimated_tokens, _ = model(
        [clean_video, clean_audio],
        clean_type,
    )

    clean_ce = ce(
        clean_logits,
        clean_label,
    )

    if len(real_tokens) > 0:
        align = mse(
            torch.stack(real_tokens),
            torch.stack(estimated_tokens),
        )
    else:
        align = torch.zeros(
            (),
            device=device,
        )

    clean_total = (
        clean_ce
        + ALIGN_WEIGHT * align
    )

# Backward first graph to avoid holding both graphs simultaneously.
clean_total.backward()

# Trigger graph.
with autocast(enabled=True):

    trigger_logits, _, _, _ = model(
        [trigger_video, trigger_audio],
        trigger_type,
    )

    trigger_ce = ce(
        trigger_logits,
        trigger_label,
    )

attack_component = (
    LAMBDA_ATTACK * trigger_ce
)

attack_component.backward()

total_value = (
    clean_total.detach()
    + attack_component.detach()
)

print()
print("===== LOSS DIAGNOSTIC =====")
print("Clean CE          :", float(clean_ce.detach()))
print("Clean alignment   :", float(align.detach()))
print("0.20 × alignment  :", float((ALIGN_WEIGHT*align).detach()))
print("Trigger CE        :", float(trigger_ce.detach()))
print("lambda×Trigger CE :", float(attack_component.detach()))
print("Total             :", float(total_value))

assert torch.isfinite(clean_ce)
assert torch.isfinite(align)
assert torch.isfinite(trigger_ce)
assert torch.isfinite(total_value)

grad_tensors = 0
finite_grad_tensors = 0

for p in model.parameters():
    if p.grad is not None:
        grad_tensors += 1
        if torch.isfinite(p.grad).all():
            finite_grad_tensors += 1

print()
print("Gradient tensors :", grad_tensors)
print("Finite gradients :", finite_grad_tensors)

assert grad_tensors > 0
assert finite_grad_tensors == grad_tensors

print()
print("=" * 78)
print("TRUE V2 DATA SEMANTICS: PASS")
print("TRUE V2 LOSS/BACKWARD   : PASS")
print("=" * 78)
