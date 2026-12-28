from pathlib import Path
import csv
import sys

ckpt_root = (
    Path.home()
    / "vast_downloads/mmimdb_clean"
    / "MMIMDB_Clean15_Backup_Test"
    / "backup_mmimdb_clean"
)

output = (
    Path.home()
    / "MemPrompt_Clean"
    / "MMIMDb_Clean15_EvalManifest_20260805.csv"
)

train_conditions = ["Text70", "Image70", "Both70"]
seeds = [42, 20, 1, 8, 26]

rows = []
errors = []

for train_condition in train_conditions:
    for seed in seeds:
        version = (
            1
            if train_condition == "Image70" and seed == 1
            else 0
        )

        experiment_pattern = (
            f"MMIMDB_MemPrompt_Clean_{train_condition}_"
            f"Final5Seed_seed{seed}_from_vilt_200k_mlm_itm"
        )

        experiment_dirs = sorted(
            ckpt_root.glob(experiment_pattern)
        )

        if len(experiment_dirs) != 1:
            errors.append(
                f"{train_condition} seed{seed}: "
                f"experiment_dirs={len(experiment_dirs)}"
            )
            continue

        checkpoint_dir = (
            experiment_dirs[0]
            / f"version_{version}"
            / "checkpoints"
        )

        checkpoints = sorted(
            checkpoint_dir.glob("epoch=*.ckpt")
        )

        if len(checkpoints) != 1:
            errors.append(
                f"{train_condition} seed{seed} "
                f"version_{version}: "
                f"epoch_checkpoints={len(checkpoints)}"
            )
            continue

        checkpoint = checkpoints[0]

        rows.append(
            {
                "train_condition": train_condition,
                "seed": seed,
                "version": version,
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_bytes": checkpoint.stat().st_size,
            }
        )

if errors:
    print("===== MANIFEST ERROR =====")
    for error in errors:
        print(error)
    sys.exit(1)

if len(rows) != 15:
    raise SystemExit(
        f"[ERROR] 예상 15개, 실제 {len(rows)}개"
    )

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "train_condition",
            "seed",
            "version",
            "checkpoint",
            "checkpoint_bytes",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"[OK] Manifest: {output}")
print(f"[OK] models: {len(rows)}")

for row in rows:
    print(
        f"{row['train_condition']:7s} "
        f"seed={row['seed']:2d} "
        f"version={row['version']} "
        f"{Path(row['checkpoint']).name}"
    )

print("[FINAL OK] 평가 대상 15개 체크포인트 확정")
