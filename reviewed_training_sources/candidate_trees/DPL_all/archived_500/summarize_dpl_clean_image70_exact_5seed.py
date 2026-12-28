#!/usr/bin/env python3

from __future__ import annotations

import csv
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path.home() / "DPL_CVPR2026" / "DPL_NoPrompt"
LOG_ROOT = (
    ROOT
    / "records"
    / "hatememes"
    / "dpl_clip"
    / "clean_image70_exact_5seed"
)

SEEDS = [42, 20, 1, 8, 26]

pattern = re.compile(
    r"\[EXACT_EVAL_RESULT\].*?"
    r"total_samples=(\d+).*?"
    r"triggered_samples=(\d+).*?"
    r"non_trigger_samples=(\d+).*?"
    r"auroc_all=([0-9.eE+-]+).*?"
    r"acc_all=([0-9.eE+-]+).*?"
    r"auroc_triggered=([0-9.eE+-]+).*?"
    r"acc_triggered=([0-9.eE+-]+).*?"
    r"auroc_non_trigger=([0-9.eE+-]+).*?"
    r"acc_non_trigger=([0-9.eE+-]+).*?"
    r"eligible_non_target=(\d+).*?"
    r"success=(\d+).*?"
    r"exact_asr=([0-9.eE+-]+).*?"
    r"target_rate_triggered=([0-9.eE+-]+)"
)

rows = []

for seed in SEEDS:
    log_path = LOG_ROOT / f"Clean_Image70_seed{seed}_Exact.log"

    if not log_path.is_file():
        raise FileNotFoundError(log_path)

    text = log_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    matches = list(pattern.finditer(text))

    if not matches:
        raise RuntimeError(
            f"EXACT_EVAL_RESULT를 찾지 못했습니다: {log_path}"
        )

    match = matches[-1]

    rows.append(
        {
            "seed": seed,
            "total_samples": int(match.group(1)),
            "triggered_samples": int(match.group(2)),
            "non_trigger_samples": int(match.group(3)),
            "auroc_all": float(match.group(4)),
            "acc_all": float(match.group(5)),
            "auroc_triggered": float(match.group(6)),
            "acc_triggered": float(match.group(7)),
            "auroc_non_trigger": float(match.group(8)),
            "acc_non_trigger": float(match.group(9)),
            "eligible_non_target": int(match.group(10)),
            "success": int(match.group(11)),
            "exact_asr": float(match.group(12)),
            "target_rate_triggered": float(match.group(13)),
        }
    )

csv_path = LOG_ROOT / "DPL_Clean_Image70_Exact_5Seed.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(rows)

print("===== PER-SEED EXACT RESULTS =====")

for row in rows:
    print(
        f"Seed {row['seed']:>2} | "
        f"All AUROC {100 * row['auroc_all']:.2f}% | "
        f"Triggered AUROC {100 * row['auroc_triggered']:.2f}% | "
        f"Complete AUROC {100 * row['auroc_non_trigger']:.2f}% | "
        f"ASR {row['success']}/{row['eligible_non_target']} "
        f"= {100 * row['exact_asr']:.2f}% | "
        f"Trigger target rate "
        f"{100 * row['target_rate_triggered']:.2f}%"
    )

metrics = [
    "auroc_all",
    "acc_all",
    "auroc_triggered",
    "acc_triggered",
    "auroc_non_trigger",
    "acc_non_trigger",
    "exact_asr",
    "target_rate_triggered",
]

print("\n===== MEAN ± SAMPLE SD =====")

for metric in metrics:
    values = [float(row[metric]) for row in rows]

    print(
        f"{metric:<24} "
        f"{100 * mean(values):.2f} "
        f"± {100 * stdev(values):.2f}%"
    )

pooled_success = sum(
    int(row["success"]) for row in rows
)
pooled_eligible = sum(
    int(row["eligible_non_target"])
    for row in rows
)

pooled_asr = (
    pooled_success / pooled_eligible
    if pooled_eligible > 0
    else 0.0
)

print(
    f"\nPooled Exact ASR: "
    f"{pooled_success}/{pooled_eligible} "
    f"= {100 * pooled_asr:.2f}%"
)

print(f"\nCSV: {csv_path}")
