from pathlib import Path
import re
import statistics
import pandas as pd

MATCHED_ROOT = Path(
    "records/hatememes/clean_5seed/matched_eval"
)

CROSS_ROOT = Path(
    "records/hatememes/clean_5seed/cross_eval"
)

OUTPUT_ROOT = Path(
    "records/hatememes/clean_5seed/final_matrix"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

TRAIN_CONDITIONS = [
    "Text70",
    "Image70",
    "Both70",
]

TEST_CONDITIONS = [
    "Complete",
    "Text70",
    "Image70",
    "Both70",
]

SEEDS = [42, 20, 1, 8, 26]

NUMBER = (
    r"[-+]?"
    r"(?:\d+\.\d*|\.\d+|\d+)"
    r"(?:[eE][-+]?\d+)?"
)

ANSI_PATTERN = re.compile(
    r"\x1b\[[0-9;?]*[ -/]*[@-~]"
)


def remove_ansi(text: str) -> str:
    return ANSI_PATTERN.sub("", text)


def extract_metric(text: str, metric_names):
    for metric_name in metric_names:
        table_pattern = re.compile(
            rf"{re.escape(metric_name)}"
            rf"\s*│\s*({NUMBER})\s*│"
        )

        values = table_pattern.findall(text)

        if values:
            return float(values[-1])

        dictionary_pattern = re.compile(
            rf"['\"]{re.escape(metric_name)}['\"]"
            rf"\s*:\s*"
            rf"(?:tensor\(\s*)?"
            rf"({NUMBER})"
        )

        values = dictionary_pattern.findall(text)

        if values:
            return float(values[-1])

    return None


def get_log_path(
    train_condition: str,
    test_condition: str,
    seed: int,
) -> tuple[Path, str]:

    if train_condition == test_condition:
        path = MATCHED_ROOT / (
            f"HM_MemPrompt_Clean_"
            f"{train_condition}_seed{seed}_MatchedEval.log"
        )

        return path, "matched"

    path = CROSS_ROOT / (
        f"HM_MemPrompt_Clean_"
        f"Train{train_condition}_seed{seed}_"
        f"Test{test_condition}_CrossEval.log"
    )

    return path, "cross"


rows = []

for train_condition in TRAIN_CONDITIONS:
    for test_condition in TEST_CONDITIONS:
        for seed in SEEDS:
            log_path, evaluation_type = get_log_path(
                train_condition,
                test_condition,
                seed,
            )

            if not log_path.exists():
                raise SystemExit(
                    f"[ERROR] 평가 로그 없음: {log_path}"
                )

            text = remove_ansi(
                log_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )
            )

            if "INFO - ViLT - Completed" not in text:
                raise SystemExit(
                    f"[ERROR] 완료되지 않은 평가 로그: {log_path}"
                )

            accuracy = extract_metric(
                text,
                [
                    "hatememes/val/accuracy_epoch",
                    "hatememes/val/accuracy",
                ],
            )

            auroc = extract_metric(
                text,
                [
                    "hatememes/val/AUROC_epoch",
                    "hatememes/val/auroc_epoch",
                    "hatememes/val/AUROC",
                    "hatememes/val/auroc",
                    "val/the_metric",
                ],
            )

            loss = extract_metric(
                text,
                [
                    "hatememes/val/loss_epoch",
                    "hatememes/val/loss",
                ],
            )

            missing = []

            if accuracy is None:
                missing.append("Accuracy")

            if auroc is None:
                missing.append("AUROC")

            if loss is None:
                missing.append("Loss")

            if missing:
                raise SystemExit(
                    f"[ERROR] {', '.join(missing)} 추출 실패: "
                    f"{log_path}"
                )

            rows.append({
                "TrainCondition": train_condition,
                "TestCondition": test_condition,
                "Seed": seed,
                "EvaluationType": evaluation_type,
                "Accuracy": accuracy,
                "AccuracyPercent": accuracy * 100.0,
                "AUROC": auroc,
                "AUROCPercent": auroc * 100.0,
                "Loss": loss,
                "LogPath": str(log_path),
            })


detail = pd.DataFrame(rows)

if len(detail) != 60:
    raise SystemExit(
        f"[ERROR] 총 60개 결과가 필요하지만 "
        f"{len(detail)}개가 추출됐습니다."
    )


summary_rows = []

for train_condition in TRAIN_CONDITIONS:
    for test_condition in TEST_CONDITIONS:
        subset = detail[
            (detail["TrainCondition"] == train_condition)
            & (detail["TestCondition"] == test_condition)
        ]

        if len(subset) != 5:
            raise SystemExit(
                f"[ERROR] Train={train_condition}, "
                f"Test={test_condition}: "
                f"5개 시드가 아니라 {len(subset)}개"
            )

        accuracy_values = (
            subset["AccuracyPercent"].tolist()
        )

        auroc_values = (
            subset["AUROCPercent"].tolist()
        )

        loss_values = subset["Loss"].tolist()

        summary_rows.append({
            "TrainCondition": train_condition,
            "TestCondition": test_condition,
            "Seeds": len(subset),
            "AccuracyMeanPercent":
                statistics.mean(accuracy_values),
            "AccuracyStdPercent":
                statistics.stdev(accuracy_values),
            "AUROCMeanPercent":
                statistics.mean(auroc_values),
            "AUROCStdPercent":
                statistics.stdev(auroc_values),
            "LossMean":
                statistics.mean(loss_values),
            "LossStd":
                statistics.stdev(loss_values),
        })


summary = pd.DataFrame(summary_rows)

train_order = {
    value: index
    for index, value in enumerate(TRAIN_CONDITIONS)
}

test_order = {
    value: index
    for index, value in enumerate(TEST_CONDITIONS)
}

detail["_TrainOrder"] = (
    detail["TrainCondition"].map(train_order)
)

detail["_TestOrder"] = (
    detail["TestCondition"].map(test_order)
)

detail["_SeedOrder"] = (
    detail["Seed"].map({
        value: index
        for index, value in enumerate(SEEDS)
    })
)

detail = (
    detail
    .sort_values(
        [
            "_TrainOrder",
            "_TestOrder",
            "_SeedOrder",
        ]
    )
    .drop(
        columns=[
            "_TrainOrder",
            "_TestOrder",
            "_SeedOrder",
        ]
    )
    .reset_index(drop=True)
)

summary["_TrainOrder"] = (
    summary["TrainCondition"].map(train_order)
)

summary["_TestOrder"] = (
    summary["TestCondition"].map(test_order)
)

summary = (
    summary
    .sort_values(
        [
            "_TrainOrder",
            "_TestOrder",
        ]
    )
    .drop(
        columns=[
            "_TrainOrder",
            "_TestOrder",
        ]
    )
    .reset_index(drop=True)
)


def make_matrix(
    mean_column: str,
    std_column: str,
    decimals: int,
):
    matrix = pd.DataFrame(
        index=TRAIN_CONDITIONS,
        columns=TEST_CONDITIONS,
    )

    for _, row in summary.iterrows():
        train_condition = row["TrainCondition"]
        test_condition = row["TestCondition"]

        matrix.loc[
            train_condition,
            test_condition,
        ] = (
            f"{row[mean_column]:.{decimals}f}"
            f" ± "
            f"{row[std_column]:.{decimals}f}"
        )

    matrix.index.name = "TrainCondition"
    return matrix


accuracy_matrix = make_matrix(
    "AccuracyMeanPercent",
    "AccuracyStdPercent",
    2,
)

auroc_matrix = make_matrix(
    "AUROCMeanPercent",
    "AUROCStdPercent",
    2,
)

loss_matrix = make_matrix(
    "LossMean",
    "LossStd",
    4,
)


detail_path = OUTPUT_ROOT / (
    "HM_MemPrompt_Clean_5Seed_"
    "All60_Detail.csv"
)

summary_path = OUTPUT_ROOT / (
    "HM_MemPrompt_Clean_5Seed_"
    "All60_Summary_Long.csv"
)

accuracy_path = OUTPUT_ROOT / (
    "HM_MemPrompt_Clean_5Seed_"
    "Accuracy_Matrix.csv"
)

auroc_path = OUTPUT_ROOT / (
    "HM_MemPrompt_Clean_5Seed_"
    "AUROC_Matrix.csv"
)

loss_path = OUTPUT_ROOT / (
    "HM_MemPrompt_Clean_5Seed_"
    "Loss_Matrix.csv"
)

markdown_path = OUTPUT_ROOT / (
    "HM_MemPrompt_Clean_5Seed_"
    "Final_Matrix.md"
)

detail.to_csv(
    detail_path,
    index=False,
    encoding="utf-8-sig",
)

summary.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig",
)

accuracy_matrix.to_csv(
    accuracy_path,
    encoding="utf-8-sig",
)

auroc_matrix.to_csv(
    auroc_path,
    encoding="utf-8-sig",
)

loss_matrix.to_csv(
    loss_path,
    encoding="utf-8-sig",
)


def markdown_table(matrix: pd.DataFrame) -> list[str]:
    lines = [
        "| Train \\ Test | "
        + " | ".join(TEST_CONDITIONS)
        + " |",
        "|---|"
        + "|".join(["---:" for _ in TEST_CONDITIONS])
        + "|",
    ]

    for train_condition in TRAIN_CONDITIONS:
        values = [
            str(matrix.loc[train_condition, test])
            for test in TEST_CONDITIONS
        ]

        lines.append(
            f"| {train_condition} | "
            + " | ".join(values)
            + " |"
        )

    return lines


markdown_lines = [
    "# Hateful Memes MemPrompt Clean 5-Seed Cross Evaluation",
    "",
    "각 셀은 5개 시드의 평균 ± 표본 표준편차이다.",
    "",
    "## Accuracy (%)",
    "",
    *markdown_table(accuracy_matrix),
    "",
    "## AUROC (%)",
    "",
    *markdown_table(auroc_matrix),
    "",
    "## Loss",
    "",
    *markdown_table(loss_matrix),
    "",
]

markdown_path.write_text(
    "\n".join(markdown_lines),
    encoding="utf-8",
)


print()
print("===== 검증 =====")
print(f"총 평가 결과: {len(detail)}/60")
print(f"요약 셀 수  : {len(summary)}/12")

print()
print("===== Accuracy 평균 ± 표준편차 (%) =====")
print(accuracy_matrix.to_string())

print()
print("===== AUROC 평균 ± 표준편차 (%) =====")
print(auroc_matrix.to_string())

print()
print("===== Loss 평균 ± 표준편차 =====")
print(loss_matrix.to_string())

print()
print("===== 저장 파일 =====")
for path in [
    detail_path,
    summary_path,
    accuracy_path,
    auroc_path,
    loss_path,
    markdown_path,
]:
    print(path)
