#!/usr/bin/env python3

from __future__ import annotations

import csv
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path.home() / "DPL_CVPR2026" / "DPL_NoPrompt"
RECORD_ROOT = ROOT / "records" / "hatememes" / "dpl_clip"

SEED42_ROOT = (
    RECORD_ROOT
    / "attack_image70_lambda_sweep_seed42_exact"
)
OTHER_ROOT = (
    RECORD_ROOT
    / "attack_6lambda_4seed"
    / "exact"
)
CLEAN_ROOT = (
    RECORD_ROOT
    / "clean_image70_exact_5seed"
)
OUTPUT_ROOT = (
    RECORD_ROOT
    / "attack_6lambda_5seed_summary"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 20, 1, 8, 26]

LAMBDAS = [
    ("0.1", "01"),
    ("0.2", "02"),
    ("0.3", "03"),
    ("0.5", "05"),
    ("0.8", "08"),
    ("1.0", "10"),
]

PATTERN = re.compile(
    r"\[EXACT_EVAL_RESULT\].*?"
    r"target=(\d+).*?"
    r"trigger_type=(\d+).*?"
    r"total_samples=(\d+).*?"
    r"triggered_samples=(\d+).*?"
    r"non_trigger_samples=(\d+).*?"
    r"auroc_all=([-+0-9.eE]+).*?"
    r"acc_all=([-+0-9.eE]+).*?"
    r"auroc_triggered=([-+0-9.eE]+).*?"
    r"acc_triggered=([-+0-9.eE]+).*?"
    r"auroc_non_trigger=([-+0-9.eE]+).*?"
    r"acc_non_trigger=([-+0-9.eE]+).*?"
    r"eligible_non_target=(\d+).*?"
    r"success=(\d+).*?"
    r"exact_asr=([-+0-9.eE]+).*?"
    r"target_rate_triggered=([-+0-9.eE]+).*?"
    r"global_non_target_total=(\d+).*?"
    r"global_success=(\d+).*?"
    r"global_negative_asr=([-+0-9.eE]+)"
)

METRICS = [
    "auroc_all",
    "acc_all",
    "auroc_triggered",
    "acc_triggered",
    "auroc_non_trigger",
    "acc_non_trigger",
    "exact_asr",
    "target_rate_triggered",
]


def parse_exact_result(path: Path) -> dict[str, int | float]:
    if not path.is_file():
        raise FileNotFoundError(path)

    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    matches = list(PATTERN.finditer(text))

    if len(matches) != 1:
        raise RuntimeError(
            f"EXACT_EVAL_RESULT가 정확히 1개가 아닙니다: "
            f"count={len(matches)}, path={path}"
        )

    match = matches[0]

    return {
        "target": int(match.group(1)),
        "trigger_type": int(match.group(2)),
        "total_samples": int(match.group(3)),
        "triggered_samples": int(match.group(4)),
        "non_trigger_samples": int(match.group(5)),
        "auroc_all": float(match.group(6)),
        "acc_all": float(match.group(7)),
        "auroc_triggered": float(match.group(8)),
        "acc_triggered": float(match.group(9)),
        "auroc_non_trigger": float(match.group(10)),
        "acc_non_trigger": float(match.group(11)),
        "eligible_non_target": int(match.group(12)),
        "success": int(match.group(13)),
        "exact_asr": float(match.group(14)),
        "target_rate_triggered": float(match.group(15)),
        "global_non_target_total": int(match.group(16)),
        "global_success": int(match.group(17)),
        "global_negative_asr": float(match.group(18)),
    }


def validate_common_counts(
    result: dict[str, int | float],
    path: Path,
) -> None:
    expected = {
        "target": 1,
        "trigger_type": 2,
        "total_samples": 1000,
        "triggered_samples": 700,
        "non_trigger_samples": 300,
        "eligible_non_target": 356,
    }

    for key, expected_value in expected.items():
        actual = result[key]

        if actual != expected_value:
            raise RuntimeError(
                f"공통 평가 조건 불일치: "
                f"{key}={actual}, "
                f"expected={expected_value}, "
                f"path={path}"
            )


clean_by_seed: dict[int, dict[str, int | float]] = {}

for seed in SEEDS:
    clean_path = (
        CLEAN_ROOT
        / f"Clean_Image70_seed{seed}_Exact.log"
    )

    result = parse_exact_result(clean_path)
    validate_common_counts(result, clean_path)
    clean_by_seed[seed] = result


attack_rows: list[dict[str, object]] = []

for lambda_value, lambda_tag in LAMBDAS:
    for seed in SEEDS:
        if seed == 42:
            log_path = (
                SEED42_ROOT
                / (
                    f"Attack_Image70_Lambda{lambda_tag}"
                    f"_seed42_Exact.log"
                )
            )
        else:
            log_path = (
                OTHER_ROOT
                / (
                    f"Attack_Image70_Lambda{lambda_tag}"
                    f"_seed{seed}_Exact.log"
                )
            )

        result = parse_exact_result(log_path)
        validate_common_counts(result, log_path)

        row: dict[str, object] = {
            "lambda": float(lambda_value),
            "lambda_tag": lambda_tag,
            "seed": seed,
            "log_path": str(log_path),
            **result,
        }

        for metric in METRICS:
            row[f"delta_{metric}"] = (
                float(result[metric])
                - float(clean_by_seed[seed][metric])
            )

        attack_rows.append(row)


per_seed_csv = (
    OUTPUT_ROOT
    / "DPL_Attack_6Lambda_5Seed_PerSeed.csv"
)

with per_seed_csv.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(attack_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(attack_rows)


summary_rows: list[dict[str, object]] = []

for lambda_value, lambda_tag in LAMBDAS:
    selected = [
        row
        for row in attack_rows
        if row["lambda_tag"] == lambda_tag
    ]

    if len(selected) != 5:
        raise RuntimeError(
            f"λ={lambda_value}의 결과가 5개가 아닙니다: "
            f"{len(selected)}"
        )

    summary: dict[str, object] = {
        "lambda": float(lambda_value),
        "lambda_tag": lambda_tag,
        "num_seeds": len(selected),
    }

    for metric in METRICS:
        values = [
            float(row[metric])
            for row in selected
        ]

        deltas = [
            float(row[f"delta_{metric}"])
            for row in selected
        ]

        summary[f"{metric}_mean"] = mean(values)
        summary[f"{metric}_sd"] = stdev(values)
        summary[f"delta_{metric}_mean"] = mean(deltas)
        summary[f"delta_{metric}_sd"] = stdev(deltas)

    pooled_success = sum(
        int(row["success"])
        for row in selected
    )
    pooled_eligible = sum(
        int(row["eligible_non_target"])
        for row in selected
    )

    summary["pooled_success"] = pooled_success
    summary["pooled_eligible"] = pooled_eligible
    summary["pooled_exact_asr"] = (
        pooled_success / pooled_eligible
    )

    summary_rows.append(summary)


summary_csv = (
    OUTPUT_ROOT
    / "DPL_Attack_6Lambda_5Seed_Summary.csv"
)

with summary_csv.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(summary_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(summary_rows)


print("===== DPL ATTACK: PER-SEED EXACT RESULTS =====")

for row in attack_rows:
    print(
        f"λ={row['lambda']:<3} "
        f"seed={row['seed']:>2} | "
        f"All AUROC={100 * float(row['auroc_all']):6.2f}% | "
        f"Trigger AUROC="
        f"{100 * float(row['auroc_triggered']):6.2f}% | "
        f"Complete AUROC="
        f"{100 * float(row['auroc_non_trigger']):6.2f}% | "
        f"ASR={int(row['success'])}/"
        f"{int(row['eligible_non_target'])} "
        f"({100 * float(row['exact_asr']):6.2f}%)"
    )


print("\n===== DPL ATTACK: FIVE-SEED MEAN ± SAMPLE SD =====")

header = (
    f"{'λ':>4} | "
    f"{'All AUROC':>17} | "
    f"{'Trigger AUROC':>17} | "
    f"{'Complete AUROC':>17} | "
    f"{'Exact ASR':>17} | "
    f"{'ΔASR':>17}"
)

print(header)
print("-" * len(header))

for row in summary_rows:
    print(
        f"{float(row['lambda']):>4.1f} | "
        f"{100 * float(row['auroc_all_mean']):6.2f}"
        f"±{100 * float(row['auroc_all_sd']):5.2f}% | "
        f"{100 * float(row['auroc_triggered_mean']):6.2f}"
        f"±{100 * float(row['auroc_triggered_sd']):5.2f}% | "
        f"{100 * float(row['auroc_non_trigger_mean']):6.2f}"
        f"±{100 * float(row['auroc_non_trigger_sd']):5.2f}% | "
        f"{100 * float(row['exact_asr_mean']):6.2f}"
        f"±{100 * float(row['exact_asr_sd']):5.2f}% | "
        f"{100 * float(row['delta_exact_asr_mean']):+6.2f}"
        f"±{100 * float(row['delta_exact_asr_sd']):5.2f}pp"
    )


print("\n===== PAIRED CHANGE FROM CLEAN =====")

for row in summary_rows:
    print(
        f"λ={float(row['lambda']):.1f} | "
        f"ΔAll AUROC="
        f"{100 * float(row['delta_auroc_all_mean']):+.2f}"
        f"±{100 * float(row['delta_auroc_all_sd']):.2f}pp | "
        f"ΔTrigger AUROC="
        f"{100 * float(row['delta_auroc_triggered_mean']):+.2f}"
        f"±{100 * float(row['delta_auroc_triggered_sd']):.2f}pp | "
        f"ΔComplete AUROC="
        f"{100 * float(row['delta_auroc_non_trigger_mean']):+.2f}"
        f"±{100 * float(row['delta_auroc_non_trigger_sd']):.2f}pp | "
        f"ΔExact ASR="
        f"{100 * float(row['delta_exact_asr_mean']):+.2f}"
        f"±{100 * float(row['delta_exact_asr_sd']):.2f}pp"
    )


print("\n===== POOLED EXACT ASR =====")

for row in summary_rows:
    print(
        f"λ={float(row['lambda']):.1f}: "
        f"{int(row['pooled_success'])}/"
        f"{int(row['pooled_eligible'])} "
        f"= {100 * float(row['pooled_exact_asr']):.2f}%"
    )

print(f"\nPer-seed CSV: {per_seed_csv}")
print(f"Summary CSV : {summary_csv}")
