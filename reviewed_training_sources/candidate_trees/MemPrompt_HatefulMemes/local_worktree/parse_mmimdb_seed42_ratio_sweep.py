from __future__ import annotations

import csv
import re
from pathlib import Path


LOG_ROOT = Path(
    "records/mmimdb/ratio_sweep_seed42"
)

OUTPUT = Path(
    "MMIMDb_MemPrompt_Seed42_RatioSweep36_20260807.csv"
)

FILE_PATTERN = re.compile(
    r"^Train(?P<train>Text70|Image70|Both70)"
    r"_Test(?P<test>Text|Image|Both)"
    r"(?P<ratio>25|50|75|100)"
    r"_seed(?P<seed>\d+)\.log$"
)

METRICS = {
    "f1_macro": "mmimdb/val/F1_Macro_epoch",
    "f1_micro": "mmimdb/val/F1_Micro_epoch",
    "f1_samples": "mmimdb/val/F1_Samples_epoch",
    "f1_weighted": "mmimdb/val/F1_Weighted_epoch",
    "loss": "mmimdb/val/loss_epoch",
}


def extract_metric(text: str, metric_name: str) -> float:
    matching_lines = [
        line
        for line in text.replace("\r", "\n").splitlines()
        if metric_name in line
    ]

    if not matching_lines:
        raise RuntimeError(
            f"metric 없음: {metric_name}"
        )

    line = matching_lines[-1]
    tail = line.split(metric_name, 1)[1]

    match = re.search(
        r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?",
        tail,
    )

    if match is None:
        raise RuntimeError(
            f"metric 값 해석 실패: {metric_name}"
        )

    return float(match.group(0))


def main() -> None:
    rows = []

    for log_path in sorted(LOG_ROOT.glob("*.log")):
        match = FILE_PATTERN.match(log_path.name)

        if match is None:
            print("[SKIP]", log_path.name)
            continue

        text = log_path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        if "INFO - ViLT - Completed" not in text:
            print("[INCOMPLETE]", log_path.name)
            continue

        row = {
            "train_condition": match.group("train"),
            "test_missing_type": match.group("test"),
            "test_missing_ratio_pct": int(
                match.group("ratio")
            ),
            "seed": int(match.group("seed")),
            "log_path": str(log_path),
        }

        for output_name, metric_name in METRICS.items():
            value = extract_metric(text, metric_name)

            if output_name == "loss":
                row[output_name] = value
            else:
                row[f"{output_name}_pct"] = value * 100

        rows.append(row)

    train_order = {
        "Text70": 0,
        "Image70": 1,
        "Both70": 2,
    }

    test_order = {
        "Text": 0,
        "Image": 1,
        "Both": 2,
    }

    rows.sort(
        key=lambda row: (
            train_order[row["train_condition"]],
            test_order[row["test_missing_type"]],
            row["test_missing_ratio_pct"],
        )
    )

    fieldnames = [
        "train_condition",
        "test_missing_type",
        "test_missing_ratio_pct",
        "seed",
        "f1_macro_pct",
        "f1_micro_pct",
        "f1_samples_pct",
        "f1_weighted_pct",
        "loss",
        "log_path",
    ]

    with OUTPUT.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 60)
    print("완료 행:", len(rows), "/ 36")
    print("CSV:", OUTPUT.resolve())
    print("=" * 60)

    for row in rows:
        print(
            f"{row['train_condition']:7s} -> "
            f"{row['test_missing_type']}"
            f"{row['test_missing_ratio_pct']:3d} | "
            f"Macro={row['f1_macro_pct']:.2f}% | "
            f"Micro={row['f1_micro_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
