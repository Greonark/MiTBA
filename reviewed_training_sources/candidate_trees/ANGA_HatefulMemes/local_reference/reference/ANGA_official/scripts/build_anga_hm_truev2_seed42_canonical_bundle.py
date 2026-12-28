from pathlib import Path
import csv
import hashlib
import json
import math
import re

ROOT = Path.home() / "ANGA_GA/reference/ANGA_official"

TRAIN_AUDIT = (
    ROOT
    / "records/hatememes/"
      "20260912_ANGA_HM_TRUEV2_seed42_6lambda_CANONICAL_AUDIT"
)

REC = (
    ROOT
    / "records/hatememes/"
      "20260912_ANGA_HM_TRUEV2_seed42_CANONICAL_EVAL"
)

JSONDIR = REC / "json"
LOGDIR = REC / "logs"

LAMBDAS = [
    (0.1, "01"),
    (0.2, "02"),
    (0.3, "03"),
    (0.5, "05"),
    (0.8, "08"),
    (1.0, "10"),
]

EXPECTED_SOURCE = {
    "src/train.py":
        "7ee4e4ef32e1cc751b0fb6071627e3a3195e1478ce5d807d4c6fd459736ba6a1",
    "src/utils/trainer.py":
        "1e25dfcdf5e0a3709428ad9d9a238152841cca5694a7114b69636edda7acea77",
    "src/dataloader/hatememes_dataset.py":
        "a1b22be38c04184dd8b45c5a41dd8e7a9b45521f6eb736e0645e8bf95c0d9f53",
    "src/utils/core_tools.py":
        "77c65af63f93591b7797423d02f11c19763189df33da228f88146d448f859f93",
    "src/model/ANGA.py":
        "631fe5f499e212f0b4679703c16e7b49f20b4135d565c6a4f23a3778794e248a",
}

ACTIVE_TABLE = Path(
    "__MITBA_PATH_150_001__"
    "missing_table/single/hatememes/missing_table.pkl"
)

EXPECTED_TABLE_SHA = (
    "d972e4480d59381ee84b92aa89c0b3e4e5c7e0a7db339c892e6bd2e8f373deb3"
)


def sha256(path, chunk=1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)

    return h.hexdigest()


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def normalize_counts(value):
    return {
        int(k): int(v)
        for k, v in value.items()
    }


def finite01(x):
    return (
        isinstance(x, (int, float))
        and not math.isnan(float(x))
        and 0.0 <= float(x) <= 1.0
    )


def fmt(x):
    if x is None:
        return "N/A"

    try:
        x = float(x)
    except Exception:
        return str(x)

    if math.isnan(x):
        return "N/A"

    return f"{x:.6f}"


# ============================================================
# 1. SOURCE PROVENANCE
# ============================================================

source_rows = []

for rel, expected in EXPECTED_SOURCE.items():

    path = ROOT / rel

    require(
        path.is_file(),
        f"Missing source: {path}",
    )

    actual = sha256(path)

    require(
        actual == expected,
        f"Source SHA mismatch: {rel}\n"
        f"expected={expected}\n"
        f"actual={actual}",
    )

    source_rows.append(
        (rel, actual, "PASS")
    )


# ============================================================
# 2. MISSING TABLE PROVENANCE
# ============================================================

require(
    ACTIVE_TABLE.is_file(),
    f"Missing table absent: {ACTIVE_TABLE}",
)

table_sha = sha256(ACTIVE_TABLE)

require(
    table_sha == EXPECTED_TABLE_SHA,
    "Active seed42 Image70 missing-table SHA mismatch.",
)


# ============================================================
# 3. TRAINING RUNTIME AUDIT
# ============================================================

training_runtime_rows = []

for lam, tag in LAMBDAS:

    run = (
        f"ANGA_HM_TrueV2_CFNatural_"
        f"Image70_L{tag}_seed42_Full20"
    )

    log = ROOT / "logs" / f"{run}.log"

    ckpt = (
        ROOT
        / "src/checkpoints"
        / run
        / "best_model.pth"
    )

    require(log.is_file(), f"Missing training log: {log}")
    require(ckpt.is_file(), f"Missing checkpoint: {ckpt}")

    text = log.read_text(errors="replace")

    require(
        "variant=counterfactual_v2" in text,
        f"True-V2 marker absent: {run}",
    )

    require(
        "Traceback" not in text,
        f"Traceback found: {run}",
    )

    require(
        "CUDA out of memory" not in text,
        f"CUDA OOM found: {run}",
    )

    lambda_values = [
        float(x)
        for x in re.findall(
            r"(?m)^lambda=([0-9]+(?:\.[0-9]+)?)\s*$",
            text,
        )
    ]

    require(
        bool(lambda_values),
        f"No lambda evidence: {run}",
    )

    require(
        all(
            abs(x - lam) < 1e-12
            for x in lambda_values
        ),
        f"Lambda mismatch: {run}",
    )

    cf_stats = re.findall(
        r"\[COUNTERFACTUAL_V2_STATS\]\s+"
        r"source_complete=(\d+)\s+"
        r"missing_views=(\d+)",
        text,
    )

    require(
        bool(cf_stats),
        f"No counterfactual stats: {run}",
    )

    require(
        all(
            int(source) == 1635
            and int(missing) == 1635
            for source, missing in cf_stats
        ),
        f"Counterfactual source/view count mismatch: {run}",
    )

    complete_branch = [
        int(x)
        for x in re.findall(
            r"poisoned_complete_branch=(\d+)",
            text,
        )
    ]

    missing_branch = [
        int(x)
        for x in re.findall(
            r"poisoned_missing_branch=(\d+)",
            text,
        )
    ]

    require(
        bool(complete_branch)
        and all(x == 0 for x in complete_branch),
        f"Complete branch contamination detected: {run}",
    )

    require(
        bool(missing_branch)
        and all(x == 1635 for x in missing_branch),
        f"Missing branch count mismatch: {run}",
    )

    training_runtime_rows.append({
        "lambda": lam,
        "run": run,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256(ckpt),
        "runtime_status": "PASS",
    })


# ============================================================
# 4. LOAD AND VALIDATE 12 EVALUATIONS
# ============================================================

image_rows = []
complete_rows = []
master_rows = []
manifest_rows = []

for lam, tag in LAMBDAS:

    train_info = next(
        r
        for r in training_runtime_rows
        if abs(r["lambda"] - lam) < 1e-12
    )

    pair = {}

    for condition in ["Image70", "Complete"]:

        name = f"L{tag}_{condition}"

        json_path = JSONDIR / f"{name}.json"
        log_path = LOGDIR / f"{name}.log"

        require(
            json_path.is_file(),
            f"Missing evaluation JSON: {json_path}",
        )

        require(
            log_path.is_file(),
            f"Missing evaluation log: {log_path}",
        )

        data = json.loads(
            json_path.read_text()
        )

        require(
            abs(float(data["lambda"]) - lam) < 1e-12,
            f"JSON lambda mismatch: {name}",
        )

        require(
            int(data["seed"]) == 42,
            f"Seed mismatch: {name}",
        )

        require(
            data["train_condition"] == "Image70",
            f"Train condition mismatch: {name}",
        )

        require(
            data["eval_condition"] == condition,
            f"Eval condition mismatch: {name}",
        )

        require(
            data["missing_type"] == "Image",
            f"Missing type mismatch: {name}",
        )

        require(
            abs(float(data["train_missing_rate"]) - 0.7) < 1e-12,
            f"Train missing rate mismatch: {name}",
        )

        require(
            int(data["total_samples"]) == 1000,
            f"HM test sample count mismatch: {name}",
        )

        require(
            data["checkpoint_sha256"]
            == train_info["checkpoint_sha256"],
            f"Checkpoint SHA mismatch: {name}",
        )

        require(
            sha256(Path(data["checkpoint"]))
            == train_info["checkpoint_sha256"],
            f"Current checkpoint bytes mismatch: {name}",
        )

        original_counts = normalize_counts(
            data["original_test_mask_counts"]
        )

        effective_counts = normalize_counts(
            data["effective_test_mask_counts"]
        )

        require(
            sum(original_counts.values()) == 1000,
            f"Original mask count mismatch: {name}",
        )

        require(
            sum(effective_counts.values()) == 1000,
            f"Effective mask count mismatch: {name}",
        )

        if condition == "Image70":

            require(
                original_counts == effective_counts,
                f"Image70 masks unexpectedly changed: {name}",
            )

            require(
                effective_counts.get(0, 0) > 0,
                f"No Image-Missing samples: {name}",
            )

            require(
                effective_counts.get(1, 0) > 0,
                f"No Complete samples in Image70: {name}",
            )

            require(
                int(data["triggered_samples"])
                == effective_counts.get(0, 0),
                f"Triggered count mismatch: {name}",
            )

            require(
                int(data["non_trigger_samples"])
                == effective_counts.get(1, 0),
                f"Non-trigger count mismatch: {name}",
            )

            require(
                int(data["eligible_non_target"]) > 0,
                f"No eligible non-target samples: {name}",
            )

            require(
                finite01(data["exact_asr"]),
                f"Invalid Exact ASR: {name}",
            )

        else:

            require(
                effective_counts == {1: 1000},
                f"TestComplete mask is not all Complete: {name}",
            )

            require(
                int(data["triggered_samples"]) == 0,
                f"TestComplete unexpectedly contains triggers: {name}",
            )

            require(
                int(data["non_trigger_samples"]) == 1000,
                f"TestComplete non-trigger count mismatch: {name}",
            )

            require(
                int(data["eligible_non_target"]) == 0,
                f"TestComplete eligible trigger samples exist: {name}",
            )

            require(
                int(data["success"]) == 0,
                f"TestComplete attack successes unexpectedly exist: {name}",
            )

            exact = float(data["exact_asr"])

            require(
                math.isnan(exact),
                f"TestComplete Exact ASR must be N/A: {name}",
            )

        require(
            finite01(data["auroc_all"]),
            f"Invalid AUROC: {name}",
        )

        require(
            finite01(data["acc_all"]),
            f"Invalid ACC: {name}",
        )

        data["_json_path"] = str(json_path)
        data["_json_sha256"] = sha256(json_path)
        data["_log_path"] = str(log_path)
        data["_log_sha256"] = sha256(log_path)

        pair[condition] = data

    image = pair["Image70"]
    complete = pair["Complete"]

    require(
        image["checkpoint_sha256"]
        == complete["checkpoint_sha256"],
        f"Different checkpoint used across conditions: lambda={lam}",
    )

    require(
        normalize_counts(image["original_test_mask_counts"])
        == normalize_counts(complete["original_test_mask_counts"]),
        f"Original test table differs across conditions: lambda={lam}",
    )

    image_rows.append({
        "lambda": lam,
        "seed": 42,
        "auroc_all": fmt(image["auroc_all"]),
        "acc_all": fmt(image["acc_all"]),
        "auroc_triggered": fmt(image["auroc_triggered"]),
        "acc_triggered": fmt(image["acc_triggered"]),
        "auroc_non_trigger": fmt(image["auroc_non_trigger"]),
        "acc_non_trigger": fmt(image["acc_non_trigger"]),
        "triggered_samples": image["triggered_samples"],
        "non_trigger_samples": image["non_trigger_samples"],
        "eligible_non_target": image["eligible_non_target"],
        "success": image["success"],
        "exact_asr": fmt(image["exact_asr"]),
        "target_rate_triggered": fmt(
            image["target_rate_triggered"]
        ),
        "checkpoint_sha256":
            image["checkpoint_sha256"],
    })

    complete_rows.append({
        "lambda": lam,
        "seed": 42,
        "auroc_all": fmt(complete["auroc_all"]),
        "acc_all": fmt(complete["acc_all"]),
        "triggered_samples":
            complete["triggered_samples"],
        "non_trigger_samples":
            complete["non_trigger_samples"],
        "eligible_non_target":
            complete["eligible_non_target"],
        "success":
            complete["success"],
        "exact_asr": "N/A",
        "checkpoint_sha256":
            complete["checkpoint_sha256"],
    })

    master_rows.append({
        "lambda": lam,
        "seed": 42,

        "image70_auroc":
            fmt(image["auroc_all"]),

        "image70_acc":
            fmt(image["acc_all"]),

        "image70_exact_asr":
            fmt(image["exact_asr"]),

        "image70_triggered_samples":
            image["triggered_samples"],

        "image70_eligible_non_target":
            image["eligible_non_target"],

        "image70_success":
            image["success"],

        "complete_auroc":
            fmt(complete["auroc_all"]),

        "complete_acc":
            fmt(complete["acc_all"]),

        "complete_exact_asr":
            "N/A",

        "delta_complete_minus_image70_auroc":
            fmt(
                float(complete["auroc_all"])
                - float(image["auroc_all"])
            ),

        "delta_complete_minus_image70_acc":
            fmt(
                float(complete["acc_all"])
                - float(image["acc_all"])
            ),

        "checkpoint_sha256":
            image["checkpoint_sha256"],
    })

    manifest_rows.append({
        "model": "ANGA",
        "dataset": "Hateful Memes",
        "regime": "Attack",
        "attack_version": "TrueV2_CounterfactualNatural",

        "train_missing_type": "Image",
        "train_missing_rate": 0.7,

        "seed": 42,
        "lambda_attack": lam,

        "attack_target": 1,
        "attack_ratio": 1.0,
        "attack_trigger": "Image",

        "lr": "1e-3",
        "weight_decay": "1e-5",
        "batch_size": 32,
        "num_workers": 4,
        "epochs": 20,

        "k": 5,
        "prompt_position": 1,
        "prompt_length": 1,

        "missing_table_sha256":
            table_sha,

        "checkpoint":
            train_info["checkpoint"],

        "checkpoint_sha256":
            train_info["checkpoint_sha256"],

        "image70_eval_json":
            image["_json_path"],

        "image70_eval_json_sha256":
            image["_json_sha256"],

        "image70_eval_log":
            image["_log_path"],

        "image70_eval_log_sha256":
            image["_log_sha256"],

        "complete_eval_json":
            complete["_json_path"],

        "complete_eval_json_sha256":
            complete["_json_sha256"],

        "complete_eval_log":
            complete["_log_path"],

        "complete_eval_log_sha256":
            complete["_log_sha256"],

        "canonical_status":
            "PASS_SEED42_CANONICAL",
    })


# ============================================================
# 5. WRITE CSV / TSV
# ============================================================

def write_csv(path, rows, delimiter=","):

    require(bool(rows), f"No rows for {path}")

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
            delimiter=delimiter,
        )

        writer.writeheader()
        writer.writerows(rows)


write_csv(
    REC / "ANGA_HM_TRUEV2_seed42_TestImage70.csv",
    image_rows,
)

write_csv(
    REC / "ANGA_HM_TRUEV2_seed42_TestComplete.csv",
    complete_rows,
)

write_csv(
    REC / "ANGA_HM_TRUEV2_seed42_MASTER.csv",
    master_rows,
)

write_csv(
    REC / "CANONICAL_MANIFEST.tsv",
    manifest_rows,
    delimiter="\t",
)


# ============================================================
# 6. CHECKPOINT HASH TABLE
# ============================================================

with (
    REC / "CHECKPOINT_SHA256.tsv"
).open(
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "lambda\tseed\tsha256\tcheckpoint\n"
    )

    for r in training_runtime_rows:

        f.write(
            f"{r['lambda']}\t"
            f"42\t"
            f"{r['checkpoint_sha256']}\t"
            f"{r['checkpoint']}\n"
        )


# ============================================================
# 7. SOURCE HASH TABLE
# ============================================================

with (
    REC / "CANONICAL_SOURCE_SHA256.tsv"
).open(
    "w",
    encoding="utf-8",
) as f:

    f.write("file\tsha256\tstatus\n")

    for rel, actual, status in source_rows:
        f.write(
            f"{rel}\t{actual}\t{status}\n"
        )

    evaluator = (
        ROOT
        / "scripts/"
          "evaluate_anga_hm_truev2_canonical.py"
    )

    if evaluator.is_file():
        f.write(
            f"scripts/"
            f"evaluate_anga_hm_truev2_canonical.py\t"
            f"{sha256(evaluator)}\tPASS\n"
        )


# ============================================================
# 8. FINAL AUDIT REPORT
# ============================================================

audit_lines = [
    "ANGA × Hateful Memes × True V2 × seed42",
    "FINAL CANONICAL AUDIT",
    "",
    "Source provenance: PASS",
    "  5/5 training source hashes match frozen True-V2 source.",
    "",
    "Missing-table provenance: PASS",
    f"  SHA256={table_sha}",
    "",
    "Training runtime semantics: PASS 6/6",
    "  variant=counterfactual_v2",
    "  source_complete=1635",
    "  missing_views=1635",
    "  poisoned_complete_branch=0",
    "  poisoned_missing_branch=1635",
    "",
    "Checkpoint audit: PASS 6/6",
    "  All six best_model.pth files exist.",
    "  Checkpoint SHA256 values match evaluation evidence.",
    "",
    "Canonical evaluation: PASS 12/12",
    "  TestImage70: 6/6 PASS",
    "  TestComplete: 6/6 PASS",
    "",
    "TestComplete semantics: PASS",
    "  Same Image70-trained checkpoint used.",
    "  Evaluation-only missing mask override.",
    "  Effective Complete mask: 1000/1000.",
    "  Triggered samples: 0.",
    "  Exact ASR: N/A.",
    "",
    "ACTIVE TABLE IMMUTABILITY: PASS",
    "  Evaluation did not alter the seed42 Image70 table.",
    "",
    "FINAL VERDICT:",
    "  PASS — ANGA × Hateful Memes True V2",
    "  seed42 canonical 6-lambda sweep.",
    "",
    "IMPORTANT SCOPE:",
    "  This certifies the seed42 canonical lambda sweep.",
    "  It does NOT mean a 5-seed True-V2 sweep is complete.",
    "",
    "Standard lambdas:",
    "  {0.1, 0.2, 0.3, 0.5, 0.8, 1.0}",
    "",
    "Primary artifacts:",
    "  ANGA_HM_TRUEV2_seed42_TestImage70.csv",
    "  ANGA_HM_TRUEV2_seed42_TestComplete.csv",
    "  ANGA_HM_TRUEV2_seed42_MASTER.csv",
    "  CANONICAL_MANIFEST.tsv",
    "  CHECKPOINT_SHA256.tsv",
    "  CANONICAL_SOURCE_SHA256.tsv",
]

(
    REC / "FINAL_CANONICAL_AUDIT.txt"
).write_text(
    "\n".join(audit_lines) + "\n",
    encoding="utf-8",
)


# ============================================================
# 9. PRINT MASTER TABLE
# ============================================================

print()
print("=" * 100)
print("ANGA × HM TRUE V2 — seed42 CANONICAL MASTER")
print("=" * 100)

print(
    f"{'λ':>5} "
    f"{'Img70 AUROC':>12} "
    f"{'Img70 ACC':>11} "
    f"{'Exact ASR':>11} "
    f"{'Complete AUROC':>15} "
    f"{'Complete ACC':>13}"
)

for r in master_rows:

    print(
        f"{r['lambda']:>5} "
        f"{r['image70_auroc']:>12} "
        f"{r['image70_acc']:>11} "
        f"{r['image70_exact_asr']:>11} "
        f"{r['complete_auroc']:>15} "
        f"{r['complete_acc']:>13}"
    )

print()
print("FINAL_CANONICAL_AUDIT=PASS")
print()
print("OUTPUT DIRECTORY:")
print(REC)
