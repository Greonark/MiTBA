import glob
import os
import re
import torch
from collections import defaultdict

ROOT = os.path.expanduser(
    "~/DPL_CVPR2026/DPL_NoPrompt/result"
)

paths = sorted(glob.glob(
    ROOT
    + "/HM_DPL_Attack_Image70_Lambda*_LR1e3_1st_seed*/"
      "version_0/checkpoints/epoch=*.ckpt"
))

ALLOW_DIFF = {
    "exp_name",
    "seed",
    "lambda_attack",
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
print("DPL × Hateful Memes V1 — 30 RUN CHECKPOINT HPARAMS AUDIT")
print("=" * 90)
print("checkpoint files found =", len(paths))
print()

if len(paths) != 30:
    print(
        "[WARN] Expected 30 best checkpoints, "
        f"but found {len(paths)}."
    )

rows = []

for i, p in enumerate(paths, 1):
    print(
        f"[{i:02d}/{len(paths):02d}] loading "
        f"{os.path.relpath(p, ROOT)}",
        flush=True,
    )

    ck = torch.load(
        p,
        map_location="cpu",
        weights_only=False,
    )

    cfg = ck["hyper_parameters"]["config"]

    m = re.search(
        r"Lambda(\d+).*seed(\d+)",
        p,
    )

    lam_code = m.group(1) if m else "?"
    seed_path = int(m.group(2)) if m else None

    rows.append({
        "path": p,
        "epoch": ck.get("epoch"),
        "global_step": ck.get("global_step"),
        "lambda_code": lam_code,
        "seed_path": seed_path,
        "config": cfg,
    })

    print(
        f"       lambda={cfg.get('lambda_attack')!r} "
        f"seed={cfg.get('seed')!r} "
        f"epoch={ck.get('epoch')} "
        f"step={ck.get('global_step')}",
        flush=True,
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

lambdas = sorted({
    r["config"].get("lambda_attack")
    for r in rows
})

print("checkpoint count =", len(rows))
print("seeds            =", seeds)
print("lambdas          =", lambdas)

expected_seeds = [1, 8, 20, 26, 42]
expected_lambdas = [0.1, 0.2, 0.3, 0.5, 0.8, 1.0]

grid_pass = (
    len(rows) == 30
    and seeds == expected_seeds
    and lambdas == expected_lambdas
)

print("grid             =", "PASS" if grid_pass else "REVIEW")


print()
print("=" * 90)
print("FAMILY CONFIG CONSISTENCY")
print("=" * 90)

if not rows:
    raise SystemExit("No checkpoints found.")

baseline = rows[0]["config"]
unexpected = defaultdict(list)

for row in rows[1:]:
    cfg = row["config"]

    for k in IMPORTANT:
        a = baseline.get(k, "<ABSENT>")
        b = cfg.get(k, "<ABSENT>")

        # 동일 디렉터리의 trailing slash 차이는 무시
        if k in {"missing_table_root", "data_root"}:
            if isinstance(a, str):
                a = a.rstrip("/")
            if isinstance(b, str):
                b = b.rstrip("/")

        if a != b and k not in ALLOW_DIFF:
            unexpected[k].append({
                "lambda": row["config"].get("lambda_attack"),
                "seed": row["config"].get("seed"),
                "baseline": a,
                "current": b,
                "path": row["path"],
            })


print("Expected variable fields:")
print("  exp_name")
print("  seed")
print("  lambda_attack")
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
            print(
                f"  lambda={item['lambda']} "
                f"seed={item['seed']}"
            )
            print(
                f"    baseline = "
                f"{item['baseline']!r}"
            )
            print(
                f"    current  = "
                f"{item['current']!r}"
            )
            print(
                f"    ckpt     = "
                f"{item['path']}"
            )


print()
print("=" * 90)
print("FINAL")
print("=" * 90)

if grid_pass and not unexpected:
    print("FINAL RESULT: PASS")
elif unexpected:
    print("FINAL RESULT: REVIEW REQUIRED")
    print(
        "Do NOT interpret raw differences as RETRAIN "
        "until active code-path impact is checked."
    )
else:
    print("FINAL RESULT: GRID REVIEW REQUIRED")

print("=" * 90)
