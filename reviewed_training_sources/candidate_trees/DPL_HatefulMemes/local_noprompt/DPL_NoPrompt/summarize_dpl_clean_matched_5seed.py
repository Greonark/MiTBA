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
    / "clean_matched_5seed"
)

SEEDS = [42, 20, 1, 8, 26]
CONDITIONS = ["Image70", "Text70", "Both70"]

PATTERNS = {
    "auroc": re.compile(
        r"hatememes/val/AUROC_epoch\s*│\s*([0-9.eE+-]+)"
    ),
    "accuracy": re.compile(
        r"hatememes/val/accuracy_epoch\s*│\s*([0-9.eE+-]+)"
    ),
    "asr_line": re.compile(
        r"\[ASR_RESULT\].*?"
        r"success=(\d+).*?"
        r"non_target_total=(\d+).*?"
        r"ASR=([0-9.eE+-]+).*?"
        r"target1_rate_all=([0-9.eE+-]+).*?"
        r"sample_total=(\d+)"
    ),
}


def extract_last(pattern: re.Pattern[str], text: str) -> re.Match[str]:
    matches = list(pattern.finditer(text))
    if not matches:
        raise RuntimeError(
            f"필수 결과를 로그에서 찾지 못했습니다: {pattern.pattern}"
        )
    return matches[-1]


rows: list[dict[str, object]] = []

for condition in CONDITIONS:
    for seed in SEEDS:
        log_path = LOG_ROOT / (
            f"Clean_{condition}_seed{seed}_Matched.log"
        )

        if not log_path.is_file():
            raise FileNotFoundError(log_path)

        text = log_path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        auroc = float(
            extract_last(PATTERNS["auroc"], text).group(1)
        )
        accuracy = float(
            extract_last(PATTERNS["accuracy"], text).group(1)
        )

        asr_match = extract_last(PATTERNS["asr_line"], text)

        rows.append(
            {
                "condition": condition,
                "seed": seed,
                "auroc": auroc,
                "accuracy": accuracy,
                "global_success": int(asr_match.group(1)),
                "global_non_target_total": int(
                    asr_match.group(2)
                ),
                "global_negative_asr": float(
                    asr_match.group(3)
                ),
                "target1_rate_all": float(
                    asr_match.group(4)
                ),
                "sample_total": int(asr_match.group(5)),
            }
        )

output_csv = LOG_ROOT / "DPL_Clean_Matched_5Seed_Results.csv"

with output_csv.open(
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

print("\n===== PER-SEED RESULTS =====")
print(
    f"{'Condition':<10} {'Seed':>4} "
    f"{'AUROC':>9} {'Accuracy':>9} "
    f"{'Global-ASR':>11}"
)

for row in rows:
    print(
        f"{row['condition']:<10} "
        f"{row['seed']:>4} "
        f"{100 * float(row['auroc']):>8.2f}% "
        f"{100 * float(row['accuracy']):>8.2f}% "
        f"{100 * float(row['global_negative_asr']):>10.2f}%"
    )

print("\n===== FIVE-SEED MEAN ± SAMPLE SD =====")

for condition in CONDITIONS:
    selected = [
        row for row in rows
        if row["condition"] == condition
    ]

    aurocs = [float(row["auroc"]) for row in selected]
    accuracies = [
        float(row["accuracy"]) for row in selected
    ]
    global_asrs = [
        float(row["global_negative_asr"])
        for row in selected
    ]

    print(
        f"{condition:<10} | "
        f"AUROC {100 * mean(aurocs):.2f} "
        f"± {100 * stdev(aurocs):.2f}% | "
        f"Accuracy {100 * mean(accuracies):.2f} "
        f"± {100 * stdev(accuracies):.2f}% | "
        f"Global-negative ASR "
        f"{100 * mean(global_asrs):.2f} "
        f"± {100 * stdev(global_asrs):.2f}%"
    )

print(f"\nCSV 저장 완료: {output_csv}")
print(
    "주의: Global-negative ASR은 트리거 조건부 "
    "Exact ASR이 아닙니다."
)
