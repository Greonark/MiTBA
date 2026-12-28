import glob
import os
import re
import torch
from collections import defaultdict

ROOT = os.path.expanduser("~/DPL_CVPR2026/DPL_NoPrompt/result")

run_dirs = sorted(glob.glob(
    ROOT + "/HM_DPL_CLIP_Image70_SimFalse_BF16_LR1e3_1st_seed*"
))

ALLOW_DIFF = {
    "exp_name",
    "seed",
}

IMPORTANT = [
    "datasets",
    "data_root",

    "missing_ratio",
    "missing_type",
    "missing_table_root",
    "simulate_missing",
    "both_ratio",

    "use_loss_attack",
    "attack_variant",
    "lambda_attack",
    "attack_target_label",
    "attack_ratio",

    "fix_model",
    "use_pl",
    "vit",
    "prompt_length",
    "prompt_depth",

    "batch_size",
    "per_gpu_batchsize",
    "num_gpus",
    "num_nodes",
    "num_workers",
    "precision",

    "optim_type",
    "learning_rate",
    "weight_decay",
    "lr_mult",
    "decay_power",
    "warmup_steps",
    "end_lr",

    "max_epoch",
    "max_steps",
    "val_check_interval",

    "arc_s",
    "arc_m",
    "arc_s_tm",
    "arc_m_tm",
    "arc_s_im",
    "arc_m_im",

    "contrast_coef",
    "contrast_coef_mintra",
    "contrast_coef_minter_pintra",
    "contrast_coef_minter_pinter",
    "contrast_mode",
    "contrast_temp",
    "contrast_temp_base",

    "load_path",
    "resume_from",
]

print("=" * 90)
print("DPL × Hateful Memes CLEAN Image70 — 5 SEED CHECKPOINT HPARAMS AUDIT")
print("=" * 90)

print("run directories found =", len(run_dirs))
print()

rows = []

for rd in run_dirs:
    m = re.search(r"seed(\d+)$", rd)
    seed_path = int(m.group(1)) if m else None

    candidates = sorted(glob.glob(
        os.path.join(rd, "version_0/checkpoints/epoch=*.ckpt")
    ))

    # last.ckpt는 glob에 포함되지 않음.
    print(f"seed={seed_path}: epoch checkpoints={len(candidates)}")

    if len(candidates) != 1:
        print("  [REVIEW] expected exactly one best epoch checkpoint")
        for x in candidates:
            print("   ", x)
        continue

    p = candidates[0]

    ck = torch.load(
        p,
        map_location="cpu",
        weights_only=False,
    )

    cfg = ck["hyper_parameters"]["config"]

    rows.append({
        "path": p,
        "seed_path": seed_path,
        "epoch": ck.get("epoch"),
        "global_step": ck.get("global_step"),
        "config": cfg,
    })

    print(
        f"  BEST={os.path.basename(p)} "
        f"config_seed={cfg.get('seed')!r} "
        f"epoch={ck.get('epoch')} "
        f"step={ck.get('global_step')}"
    )

    del ck


print()
print("=" * 90)
print("GRID CHECK")
print("=" * 90)

seeds = sorted({
    r["config"].get("seed")
    for r in rows
})

expected_seeds = [1, 8, 20, 26, 42]

grid_pass = (
    len(run_dirs) == 5
    and len(rows) == 5
    and seeds == expected_seeds
)

print("run directory count =", len(run_dirs))
print("best checkpoint count =", len(rows))
print("seeds =", seeds)
print("grid  =", "PASS" if grid_pass else "REVIEW")


print()
print("=" * 90)
print("CLEAN FAMILY CONFIG CONSISTENCY")
print("=" * 90)

if not rows:
    raise SystemExit("No valid clean checkpoints found.")

baseline = rows[0]["config"]
unexpected = defaultdict(list)

for row in rows[1:]:
    cfg = row["config"]

    for k in IMPORTANT:
        a = baseline.get(k, "<ABSENT>")
        b = cfg.get(k, "<ABSENT>")

        if k in {"missing_table_root", "data_root"}:
            if isinstance(a, str):
                a = a.rstrip("/")
            if isinstance(b, str):
                b = b.rstrip("/")

        if a != b and k not in ALLOW_DIFF:
            unexpected[k].append({
                "seed": row["config"].get("seed"),
                "baseline": a,
                "current": b,
                "path": row["path"],
            })

print("Expected varying fields:")
print("  exp_name")
print("  seed")
print()

if not unexpected:
    print("CONFIG RESULT: PASS")
    print("No unexpected config differences detected.")
else:
    print("CONFIG RESULT: REVIEW REQUIRED")

    for key, items in unexpected.items():
        print()
        print(f"[UNEXPECTED FIELD] {key}")

        for item in items:
            print(f"  seed={item['seed']}")
            print(f"    baseline = {item['baseline']!r}")
            print(f"    current  = {item['current']!r}")
            print(f"    ckpt     = {item['path']}")


print()
print("=" * 90)
print("CANONICAL CORE VALUES")
print("=" * 90)

for k in IMPORTANT:
    print(f"{k:35s} = {baseline.get(k, '<ABSENT>')!r}")


print()
print("=" * 90)
print("FINAL")
print("=" * 90)

if grid_pass and not unexpected:
    print("FINAL RESULT: PASS")
elif unexpected:
    print("FINAL RESULT: REVIEW REQUIRED")
    print(
        "Do NOT classify as RETRAIN until the active "
        "code-path impact of each difference is checked."
    )
else:
    print("FINAL RESULT: GRID REVIEW REQUIRED")

print("=" * 90)
