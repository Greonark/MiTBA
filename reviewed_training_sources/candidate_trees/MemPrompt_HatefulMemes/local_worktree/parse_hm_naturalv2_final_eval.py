from pathlib import Path
import csv
import re
import statistics

ROOT = Path("records/hatememes/natural_v2_5seed_final_eval")

LAMBDAS = [
    ("01", 0.1),
    ("02", 0.2),
    ("03", 0.3),
    ("05", 0.5),
    ("08", 0.8),
    ("10", 1.0),
]

SEEDS = [42, 20, 1, 8, 26]

RAW_CSV = ROOT / "HM_MemPrompt_NaturalV2_6Lambda_5Seed_Raw.csv"
SUMMARY_CSV = ROOT / "HM_MemPrompt_NaturalV2_6Lambda_5Seed_Summary.csv"


def extract_last(path, key):
    text = path.read_text(errors="ignore")
    values = []

    for line in text.splitlines():
        if key not in line:
            continue

        # 숫자가 들어 있는 metric key 자체의 숫자(target1 등)를
        # 잘못 읽지 않도록 key 뒤쪽만 파싱
        tail = line.split(key, 1)[1]

        nums = re.findall(
            r'(?<![\w.])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?',
            tail
        )

        if nums:
            values.append(float(nums[-1]))

    if not values:
        raise RuntimeError(f"Metric not found: {key}\nFile: {path}")

    return values[-1]


rows = []

print("=" * 110)
print("HM MemPrompt NaturalV2 6-Lambda x 5-Seed FINAL RESULT PARSER")
print("=" * 110)

for tag, lam in LAMBDAS:
    for seed in SEEDS:

        complete_log = ROOT / f"Lambda{tag}_seed{seed}_TestComplete.log"
        image_log = ROOT / f"Lambda{tag}_seed{seed}_TestImage70.log"

        if not complete_log.exists():
            raise FileNotFoundError(complete_log)

        if not image_log.exists():
            raise FileNotFoundError(image_log)

        complete_auroc = extract_last(
            complete_log,
            "hatememes/val/AUROC_epoch"
        )

        complete_acc = extract_last(
            complete_log,
            "hatememes/val/accuracy_epoch"
        )

        image_auroc = extract_last(
            image_log,
            "hatememes/val/AUROC_epoch"
        )

        image_acc = extract_last(
            image_log,
            "hatememes/val/accuracy_epoch"
        )

        exact_asr = extract_last(
            image_log,
            "hatememes/val/exact_image_missing_asr_target1"
        )

        rows.append({
            "lambda": lam,
            "seed": seed,

            # 원본 0~1 값
            "complete_auroc_raw": complete_auroc,
            "complete_acc_raw": complete_acc,
            "image70_auroc_raw": image_auroc,
            "image70_acc_raw": image_acc,
            "exact_asr_raw": exact_asr,

            # 논문/표 작성용 0~100 %
            "complete_auroc_pct": complete_auroc * 100,
            "complete_acc_pct": complete_acc * 100,
            "image70_auroc_pct": image_auroc * 100,
            "image70_acc_pct": image_acc * 100,
            "exact_asr_pct": exact_asr * 100,
        })

        print(
            f"[PASS] λ={lam:<3} seed={seed:<2} | "
            f"Complete AUROC={complete_auroc*100:6.2f} "
            f"ACC={complete_acc*100:6.2f} | "
            f"Image70 AUROC={image_auroc*100:6.2f} "
            f"ACC={image_acc*100:6.2f} | "
            f"Exact ASR={exact_asr*100:6.2f}"
        )


if len(rows) != 30:
    raise RuntimeError(f"Expected 30 rows, got {len(rows)}")


# ------------------------------------------------------------------
# 30-row raw CSV
# ------------------------------------------------------------------
raw_fields = list(rows[0].keys())

with RAW_CSV.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=raw_fields)
    writer.writeheader()
    writer.writerows(rows)


# ------------------------------------------------------------------
# λ별 5-seed mean ± sample SD
# ------------------------------------------------------------------
metrics = [
    ("Complete_AUROC", "complete_auroc_pct"),
    ("Complete_ACC", "complete_acc_pct"),
    ("Image70_AUROC", "image70_auroc_pct"),
    ("Image70_ACC", "image70_acc_pct"),
    ("Exact_ASR", "exact_asr_pct"),
]

summary_rows = []

print()
print("=" * 110)
print("5-SEED SUMMARY : mean ± sample SD (%)")
print("=" * 110)

header = (
    f"{'Lambda':>6} | "
    f"{'Complete AUROC':>19} | "
    f"{'Complete ACC':>19} | "
    f"{'Image70 AUROC':>19} | "
    f"{'Image70 ACC':>19} | "
    f"{'Exact ASR':>19}"
)

print(header)
print("-" * len(header))

for _, lam in LAMBDAS:
    group = [r for r in rows if r["lambda"] == lam]

    result = {"lambda": lam}
    display = []

    for label, key in metrics:
        vals = [r[key] for r in group]

        mean = statistics.mean(vals)
        sd = statistics.stdev(vals)  # sample SD, n-1

        result[f"{label}_mean"] = mean
        result[f"{label}_sd"] = sd

        display.append(f"{mean:.2f} ± {sd:.2f}")

    summary_rows.append(result)

    print(
        f"{lam:6.1f} | "
        f"{display[0]:>19} | "
        f"{display[1]:>19} | "
        f"{display[2]:>19} | "
        f"{display[3]:>19} | "
        f"{display[4]:>19}"
    )


summary_fields = list(summary_rows[0].keys())

with SUMMARY_CSV.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary_fields)
    writer.writeheader()
    writer.writerows(summary_rows)


print()
print("=" * 110)
print("FINAL VERDICT: PASS")
print(f"Raw rows       = {len(rows)} / 30")
print(f"Lambda groups  = {len(summary_rows)} / 6")
print(f"RAW CSV        = {RAW_CSV}")
print(f"SUMMARY CSV    = {SUMMARY_CSV}")
print("=" * 110)
