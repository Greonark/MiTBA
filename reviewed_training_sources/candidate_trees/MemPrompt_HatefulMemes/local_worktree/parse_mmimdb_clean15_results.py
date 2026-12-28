from pathlib import Path
from collections import defaultdict
import csv
import re
import statistics

root = Path.home() / "MemPrompt_Clean"

manifest_path = (
    root / "MMIMDb_Clean15_EvalManifest_20260805.csv"
)

log_root = (
    root / "records/mmimdb/local_clean15_full"
)

output_detail = (
    root / "MMIMDb_Clean15_Eval60_Results_20260805.csv"
)

output_summary = (
    root / "MMIMDb_Clean15_5Seed_Summary_20260805.csv"
)

test_conditions = [
    "Complete",
    "Text70",
    "Image70",
    "Both70",
]

metric_patterns = {
    "f1_macro": re.compile(
        r"mmimdb/val/F1_Macro_epoch\s*│\s*"
        r"([0-9eE+\-.]+)"
    ),
    "f1_micro": re.compile(
        r"mmimdb/val/F1_Micro_epoch\s*│\s*"
        r"([0-9eE+\-.]+)"
    ),
    "f1_samples": re.compile(
        r"mmimdb/val/F1_Samples_epoch\s*│\s*"
        r"([0-9eE+\-.]+)"
    ),
    "f1_weighted": re.compile(
        r"mmimdb/val/F1_Weighted_epoch\s*│\s*"
        r"([0-9eE+\-.]+)"
    ),
    "loss": re.compile(
        r"mmimdb/val/loss_epoch\s*│\s*"
        r"([0-9eE+\-.]+)"
    ),
}

with manifest_path.open(
    newline="",
    encoding="utf-8",
) as f:
    manifest = list(csv.DictReader(f))

detail_rows = []

for model in manifest:
    train_condition = model["train_condition"]
    seed = int(model["seed"])

    for test_condition in test_conditions:
        run_id = (
            f"Train{train_condition}_seed{seed}_"
            f"Test{test_condition}_Full"
        )

        log_path = log_root / f"{run_id}.log"

        row = {
            "train_condition": train_condition,
            "seed": seed,
            "test_condition": test_condition,
            "version": int(model["version"]),
            "checkpoint": model["checkpoint"],
            "log": str(log_path),
            "status": "MISSING",
            "f1_macro": "",
            "f1_macro_pct": "",
            "f1_micro": "",
            "f1_micro_pct": "",
            "f1_samples": "",
            "f1_samples_pct": "",
            "f1_weighted": "",
            "f1_weighted_pct": "",
            "loss": "",
        }

        if log_path.exists():
            text = log_path.read_text(
                encoding="utf-8",
                errors="replace",
            )

            completed = (
                "INFO - ViLT - Completed" in text
                and "F1_Macro_epoch" in text
            )

            row["status"] = (
                "COMPLETED" if completed else "INCOMPLETE"
            )

            for name, pattern in metric_patterns.items():
                matches = pattern.findall(text)

                if not matches:
                    continue

                value = float(matches[-1])
                row[name] = value

                if name.startswith("f1_"):
                    row[f"{name}_pct"] = value * 100.0

        detail_rows.append(row)

detail_fields = [
    "train_condition",
    "seed",
    "test_condition",
    "version",
    "checkpoint",
    "log",
    "status",
    "f1_macro",
    "f1_macro_pct",
    "f1_micro",
    "f1_micro_pct",
    "f1_samples",
    "f1_samples_pct",
    "f1_weighted",
    "f1_weighted_pct",
    "loss",
]

with output_detail.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=detail_fields,
    )
    writer.writeheader()
    writer.writerows(detail_rows)

grouped = defaultdict(list)

for row in detail_rows:
    if (
        row["status"] == "COMPLETED"
        and row["f1_macro"] != ""
    ):
        key = (
            row["train_condition"],
            row["test_condition"],
        )
        grouped[key].append(row)

summary_rows = []

for train_condition in [
    "Text70",
    "Image70",
    "Both70",
]:
    for test_condition in test_conditions:
        rows = grouped.get(
            (train_condition, test_condition),
            [],
        )

        summary = {
            "train_condition": train_condition,
            "test_condition": test_condition,
            "completed_seeds": len(rows),
            "f1_macro_mean_pct": "",
            "f1_macro_std_pct": "",
            "f1_micro_mean_pct": "",
            "f1_micro_std_pct": "",
            "f1_samples_mean_pct": "",
            "f1_samples_std_pct": "",
            "f1_weighted_mean_pct": "",
            "f1_weighted_std_pct": "",
        }

        if rows:
            for metric in (
                "f1_macro",
                "f1_micro",
                "f1_samples",
                "f1_weighted",
            ):
                values = [
                    float(row[metric]) * 100.0
                    for row in rows
                ]

                summary[f"{metric}_mean_pct"] = (
                    statistics.mean(values)
                )

                summary[f"{metric}_std_pct"] = (
                    statistics.stdev(values)
                    if len(values) >= 2
                    else 0.0
                )

        summary_rows.append(summary)

summary_fields = [
    "train_condition",
    "test_condition",
    "completed_seeds",
    "f1_macro_mean_pct",
    "f1_macro_std_pct",
    "f1_micro_mean_pct",
    "f1_micro_std_pct",
    "f1_samples_mean_pct",
    "f1_samples_std_pct",
    "f1_weighted_mean_pct",
    "f1_weighted_std_pct",
]

with output_summary.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=summary_fields,
    )
    writer.writeheader()
    writer.writerows(summary_rows)

completed_count = sum(
    row["status"] == "COMPLETED"
    for row in detail_rows
)

print(f"[RESULT] completed={completed_count}/60")
print(f"[RESULT] detail={output_detail}")
print(f"[RESULT] summary={output_summary}")
