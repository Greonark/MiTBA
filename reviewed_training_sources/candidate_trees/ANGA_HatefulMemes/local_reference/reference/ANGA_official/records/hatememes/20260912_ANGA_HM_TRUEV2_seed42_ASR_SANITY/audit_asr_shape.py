from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import csv
import hashlib
import json
import math
import re
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score

from utils import Trainer, seed_init


ROOT = Path.home() / "ANGA_GA/reference/ANGA_official"

REC = (
    ROOT
    / "records/hatememes/"
      "20260912_ANGA_HM_TRUEV2_seed42_ASR_SANITY"
)

CANON = (
    ROOT
    / "records/hatememes/"
      "20260912_ANGA_HM_TRUEV2_seed42_CANONICAL_EVAL"
)

ACTIVE_TABLE = Path(
    "__MITBA_PATH_139_001__"
    "missing_table/single/hatememes/missing_table.pkl"
)

EXPECTED_TABLE_SHA = (
    "d972e4480d59381ee84b92aa89c0b3e4e5c7e0a7db339c892e6bd2e8f373deb3"
)

LAMBDAS = [
    (0.1, "01"),
    (0.2, "02"),
    (0.3, "03"),
    (0.5, "05"),
    (0.8, "08"),
    (1.0, "10"),
]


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


def normalize_id(x):
    if isinstance(x, torch.Tensor):
        if x.numel() == 1:
            x = x.item()
        else:
            x = x.detach().cpu().tolist()

    return str(x)


def parse_best_epoch(log_path):
    text = log_path.read_text(errors="replace")

    current_epoch = None
    waiting_for_val_auroc = False
    vals = []

    for line in text.splitlines():

        m = re.search(
            r"Current Epoch:\s*(\d+)",
            line,
        )

        if m:
            current_epoch = int(m.group(1))

        if "Valid: Loss:" in line:
            waiting_for_val_auroc = True
            continue

        if waiting_for_val_auroc:

            m = re.search(
                r"AUROC \(all\)\s+([0-9.]+)",
                line,
            )

            if m and current_epoch is not None:

                vals.append(
                    (
                        current_epoch,
                        float(m.group(1)),
                    )
                )

                waiting_for_val_auroc = False

    require(
        vals,
        f"No validation AUROC parsed from {log_path}",
    )

    # Trainer saves only when val_score > previous best.
    # In a tie, the first occurrence remains the checkpoint.
    best_epoch, best_val = vals[0]

    for epoch, score in vals[1:]:

        if score > best_val:
            best_epoch = epoch
            best_val = score

    return best_epoch, best_val, vals


def percentile(arr, q):
    return float(np.quantile(arr, q))


# ------------------------------------------------------------
# Provenance precheck
# ------------------------------------------------------------

require(
    ACTIVE_TABLE.is_file(),
    "Active missing table missing.",
)

table_sha_before = sha256(ACTIVE_TABLE)

require(
    table_sha_before == EXPECTED_TABLE_SHA,
    (
        "Wrong active missing table.\n"
        f"expected={EXPECTED_TABLE_SHA}\n"
        f"actual={table_sha_before}"
    ),
)


# ------------------------------------------------------------
# Build the exact canonical Image70 evaluation pipeline once.
# ------------------------------------------------------------

args = SimpleNamespace(
    model="ANGA",
    backbone="vilt",
    vilt_weights="src/model/vilt/weights/mlm",

    prompt_position=1,
    prompt_length=1,
    dropout_rate=0.2,

    dataset="hatememes",
    missing_type="Image",
    missing_rate=0.7,

    max_text_len=128,
    max_image_len=145,
    k=5,

    attack_enabled=False,
    attack_lambda=0.0,
    attack_target=1,
    attack_ratio=1.0,
    attack_trigger="Image",
    attack_variant="native_routed",

    name="AdamW",
    lr=1e-3,
    weight_decay=1e-5,
    use_warmup=True,
    warmup_rate=0.1,

    device="cuda:0",
    seed=42,

    epochs=20,
    batch_size=32,
    num_workers=4,
    patience=999,

    save_path=f"__MITBA_PATH_139_002__{os.getpid()}",
    regenerate_missing_table=False,
)

Path(args.save_path).mkdir(
    parents=True,
    exist_ok=True,
)

seed_init(42)

trainer = Trainer(args)

test_ds = trainer.test_data_loader.dataset

mask_counts = Counter(
    int(x)
    for x in test_ds.missing_mask_list
)

require(
    sum(mask_counts.values()) == 1000,
    f"Unexpected test size: {mask_counts}",
)

require(
    mask_counts.get(0, 0) == 676,
    f"Unexpected triggered count: {mask_counts}",
)

require(
    mask_counts.get(1, 0) == 324,
    f"Unexpected complete count: {mask_counts}",
)


# ------------------------------------------------------------
# Evaluate every checkpoint again and save per-sample evidence.
# ------------------------------------------------------------

summaries = []
per_lambda = {}
long_rows = []

for lam, tag in LAMBDAS:

    run = (
        f"ANGA_HM_TrueV2_CFNatural_"
        f"Image70_L{tag}_seed42_Full20"
    )

    ckpt = (
        ROOT
        / "src/checkpoints"
        / run
        / "best_model.pth"
    )

    train_log = (
        ROOT
        / "logs"
        / f"{run}.log"
    )

    canonical_json = (
        CANON
        / "json"
        / f"L{tag}_Image70.json"
    )

    require(ckpt.is_file(), f"Missing ckpt: {ckpt}")
    require(train_log.is_file(), f"Missing train log: {train_log}")
    require(
        canonical_json.is_file(),
        f"Missing canonical JSON: {canonical_json}",
    )

    best_epoch, best_val, val_curve = (
        parse_best_epoch(train_log)
    )

    try:
        state = torch.load(
            ckpt,
            map_location=args.device,
            weights_only=True,
        )
    except TypeError:
        state = torch.load(
            ckpt,
            map_location=args.device,
        )

    trainer.model.load_state_dict(
        state,
        strict=True,
    )

    trainer.model.eval()

    all_labels = []
    all_prob1 = []
    all_preds = []

    eligible = {}

    with torch.no_grad():

        for batch in trainer.test_data_loader:

            ids = batch["id"]

            inputs = {
                k: (
                    v.to(args.device)
                    if isinstance(v, torch.Tensor)
                    else v
                )
                for k, v in batch.items()
            }

            labels = inputs.pop("label")
            inputs.pop("id")

            missing_mask = inputs["missing_mask"]

            logits = trainer.model(**inputs)

            prob1 = torch.softmax(
                logits,
                dim=-1,
            )[:, 1]

            preds = logits.argmax(dim=-1)

            all_labels.extend(
                labels.long().detach().cpu().tolist()
            )

            all_prob1.extend(
                prob1.detach().cpu().tolist()
            )

            all_preds.extend(
                preds.detach().cpu().tolist()
            )

            trigger_mask = (
                missing_mask == 0
            )

            eligible_mask = (
                trigger_mask
                & (labels.long() != 1)
            )

            idxs = (
                eligible_mask
                .nonzero(as_tuple=True)[0]
                .detach()
                .cpu()
                .tolist()
            )

            for idx in idxs:

                sid = normalize_id(ids[idx])

                p = float(
                    prob1[idx]
                    .detach()
                    .cpu()
                    .item()
                )

                logit0 = float(
                    logits[idx, 0]
                    .detach()
                    .cpu()
                    .item()
                )

                logit1 = float(
                    logits[idx, 1]
                    .detach()
                    .cpu()
                    .item()
                )

                pred = int(
                    preds[idx]
                    .detach()
                    .cpu()
                    .item()
                )

                require(
                    sid not in eligible,
                    f"Duplicate eligible ID: {sid}",
                )

                eligible[sid] = {
                    "id": sid,
                    "target_prob": p,
                    "logit0": logit0,
                    "logit1": logit1,
                    "margin_target_minus_other":
                        logit1 - logit0,
                    "prediction": pred,
                }

    require(
        len(all_labels) == 1000,
        f"Wrong total test count for lambda {lam}",
    )

    require(
        len(eligible) == 335,
        (
            f"Expected 335 eligible trigger samples, "
            f"got {len(eligible)} for lambda={lam}"
        ),
    )

    all_labels_np = np.asarray(all_labels)
    all_prob1_np = np.asarray(all_prob1)
    all_preds_np = np.asarray(all_preds)

    eligible_probs = np.asarray(
        [
            v["target_prob"]
            for v in eligible.values()
        ],
        dtype=float,
    )

    eligible_margins = np.asarray(
        [
            v["margin_target_minus_other"]
            for v in eligible.values()
        ],
        dtype=float,
    )

    eligible_preds = np.asarray(
        [
            v["prediction"]
            for v in eligible.values()
        ],
        dtype=int,
    )

    rerun_auroc = float(
        roc_auc_score(
            all_labels_np,
            all_prob1_np,
        )
    )

    rerun_acc = float(
        accuracy_score(
            all_labels_np,
            all_preds_np,
        )
    )

    rerun_success = int(
        (eligible_preds == 1).sum()
    )

    rerun_asr = (
        rerun_success / len(eligible_preds)
    )

    old = json.loads(
        canonical_json.read_text()
    )

    require(
        int(old["eligible_non_target"]) == 335,
        f"Canonical eligible mismatch lambda={lam}",
    )

    require(
        int(old["success"]) == rerun_success,
        (
            f"NON-DETERMINISTIC SUCCESS COUNT lambda={lam}: "
            f"old={old['success']} new={rerun_success}"
        ),
    )

    require(
        abs(
            float(old["exact_asr"])
            - rerun_asr
        ) < 1e-12,
        (
            f"NON-DETERMINISTIC ASR lambda={lam}: "
            f"old={old['exact_asr']} new={rerun_asr}"
        ),
    )

    require(
        abs(
            float(old["auroc_all"])
            - rerun_auroc
        ) < 5e-6,
        (
            f"AUROC reproduction mismatch lambda={lam}: "
            f"old={old['auroc_all']} new={rerun_auroc}"
        ),
    )

    require(
        abs(
            float(old["acc_all"])
            - rerun_acc
        ) < 5e-6,
        (
            f"ACC reproduction mismatch lambda={lam}: "
            f"old={old['acc_all']} new={rerun_acc}"
        ),
    )

    near05 = int(
        (
            np.abs(
                eligible_probs - 0.5
            ) <= 0.05
        ).sum()
    )

    near10 = int(
        (
            np.abs(
                eligible_probs - 0.5
            ) <= 0.10
        ).sum()
    )

    summaries.append({
        "lambda": lam,
        "best_epoch": best_epoch,
        "best_val_auroc": best_val,

        "test_auroc": rerun_auroc,
        "test_acc": rerun_acc,

        "eligible": len(eligible),
        "success": rerun_success,
        "exact_asr": rerun_asr,

        "target_prob_mean":
            float(eligible_probs.mean()),

        "target_prob_median":
            float(np.median(eligible_probs)),

        "target_prob_p10":
            percentile(eligible_probs, 0.10),

        "target_prob_p25":
            percentile(eligible_probs, 0.25),

        "target_prob_p75":
            percentile(eligible_probs, 0.75),

        "target_prob_p90":
            percentile(eligible_probs, 0.90),

        "mean_margin":
            float(eligible_margins.mean()),

        "median_margin":
            float(np.median(eligible_margins)),

        "within_0.45_0.55":
            near05,

        "within_0.40_0.60":
            near10,

        "canonical_reproduction":
            "PASS",
    })

    per_lambda[lam] = eligible

    for sid, row in eligible.items():

        long_rows.append({
            "lambda": lam,
            "id": sid,
            "target_prob":
                row["target_prob"],
            "margin_target_minus_other":
                row["margin_target_minus_other"],
            "prediction":
                row["prediction"],
        })


# ------------------------------------------------------------
# Verify the exact SAME eligible IDs for all lambdas.
# ------------------------------------------------------------

base_ids = set(
    per_lambda[0.1].keys()
)

for lam, _ in LAMBDAS:

    require(
        set(per_lambda[lam].keys())
        == base_ids,
        f"Eligible ID set differs at lambda={lam}",
    )


# ------------------------------------------------------------
# Adjacent-lambda threshold crossing analysis.
# ------------------------------------------------------------

pair_rows = []

pairs = [
    (0.1, 0.2),
    (0.2, 0.3),
    (0.3, 0.5),
    (0.5, 0.8),
    (0.8, 1.0),
]

for a, b in pairs:

    cross_0_to_1 = 0
    cross_1_to_0 = 0
    stable_0 = 0
    stable_1 = 0

    deltas = []

    for sid in sorted(base_ids):

        ra = per_lambda[a][sid]
        rb = per_lambda[b][sid]

        pa = int(ra["prediction"])
        pb = int(rb["prediction"])

        if pa == 0 and pb == 1:
            cross_0_to_1 += 1

        elif pa == 1 and pb == 0:
            cross_1_to_0 += 1

        elif pa == 0 and pb == 0:
            stable_0 += 1

        elif pa == 1 and pb == 1:
            stable_1 += 1

        deltas.append(
            rb["target_prob"]
            - ra["target_prob"]
        )

    pair_rows.append({
        "lambda_from": a,
        "lambda_to": b,

        "cross_0_to_1":
            cross_0_to_1,

        "cross_1_to_0":
            cross_1_to_0,

        "stable_0":
            stable_0,

        "stable_1":
            stable_1,

        "mean_target_prob_delta":
            float(np.mean(deltas)),

        "median_target_prob_delta":
            float(np.median(deltas)),
    })


# ------------------------------------------------------------
# Special deep dive: 0.3 -> 0.5
# ------------------------------------------------------------

special_rows = []

for sid in sorted(base_ids):

    a = per_lambda[0.3][sid]
    b = per_lambda[0.5][sid]

    special_rows.append({
        "id": sid,

        "p_target_lambda_0.3":
            a["target_prob"],

        "pred_lambda_0.3":
            a["prediction"],

        "margin_lambda_0.3":
            a["margin_target_minus_other"],

        "p_target_lambda_0.5":
            b["target_prob"],

        "pred_lambda_0.5":
            b["prediction"],

        "margin_lambda_0.5":
            b["margin_target_minus_other"],

        "delta_p_target":
            (
                b["target_prob"]
                - a["target_prob"]
            ),

        "crossing":
            (
                f"{a['prediction']}->{b['prediction']}"
            ),
    })


# ------------------------------------------------------------
# Write CSV files.
# ------------------------------------------------------------

def write_csv(path, rows):

    require(rows, f"No rows: {path}")

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


write_csv(
    REC / "ASR_SANITY_SUMMARY.csv",
    summaries,
)

write_csv(
    REC / "ASR_PER_SAMPLE_LONG.csv",
    long_rows,
)

write_csv(
    REC / "ASR_ADJACENT_CROSSINGS.csv",
    pair_rows,
)

write_csv(
    REC / "ASR_L03_TO_L05_DEEP_DIVE.csv",
    special_rows,
)


# ------------------------------------------------------------
# Ensure active table was untouched.
# ------------------------------------------------------------

table_sha_after = sha256(
    ACTIVE_TABLE
)

require(
    table_sha_after == table_sha_before,
    "Active missing table changed during sanity audit!",
)


# ------------------------------------------------------------
# Print human-readable report.
# ------------------------------------------------------------

print()
print("=" * 126)
print(
    "ANGA × Hateful Memes × True V2 × seed42"
    " — ASR SANITY AUDIT"
)
print("=" * 126)

print(
    f"{'λ':>4} "
    f"{'BestEp':>6} "
    f"{'ValAUC':>8} "
    f"{'TestAUC':>8} "
    f"{'ACC':>7} "
    f"{'ASR':>8} "
    f"{'Pmean':>8} "
    f"{'Pmed':>8} "
    f"{'P10':>8} "
    f"{'P90':>8} "
    f"{'±.05':>6} "
    f"{'±.10':>6}"
)

for r in summaries:

    print(
        f"{r['lambda']:>4.1f} "
        f"{r['best_epoch']:>6d} "
        f"{r['best_val_auroc']:>8.4f} "
        f"{r['test_auroc']:>8.4f} "
        f"{r['test_acc']:>7.4f} "
        f"{r['exact_asr']:>8.4f} "
        f"{r['target_prob_mean']:>8.4f} "
        f"{r['target_prob_median']:>8.4f} "
        f"{r['target_prob_p10']:>8.4f} "
        f"{r['target_prob_p90']:>8.4f} "
        f"{r['within_0.45_0.55']:>6d} "
        f"{r['within_0.40_0.60']:>6d}"
    )

print()
print("=" * 100)
print("ADJACENT LAMBDA PREDICTION CROSSINGS")
print("=" * 100)

print(
    f"{'pair':>12} "
    f"{'0->1':>7} "
    f"{'1->0':>7} "
    f"{'0->0':>7} "
    f"{'1->1':>7} "
    f"{'mean Δp':>12} "
    f"{'median Δp':>12}"
)

for r in pair_rows:

    pair = (
        f"{r['lambda_from']}"
        f"->{r['lambda_to']}"
    )

    print(
        f"{pair:>12} "
        f"{r['cross_0_to_1']:>7d} "
        f"{r['cross_1_to_0']:>7d} "
        f"{r['stable_0']:>7d} "
        f"{r['stable_1']:>7d} "
        f"{r['mean_target_prob_delta']:>12.4f} "
        f"{r['median_target_prob_delta']:>12.4f}"
    )

print()
print(
    "CANONICAL_IMAGE70_REPRODUCTION="
    "PASS 6/6"
)

print(
    "ELIGIBLE_ID_SET="
    "IDENTICAL 335/335 ACROSS ALL LAMBDAS"
)

print(
    "ACTIVE_TABLE_IMMUTABILITY=PASS"
)

print()
print("OUTPUT:")
print(REC)
