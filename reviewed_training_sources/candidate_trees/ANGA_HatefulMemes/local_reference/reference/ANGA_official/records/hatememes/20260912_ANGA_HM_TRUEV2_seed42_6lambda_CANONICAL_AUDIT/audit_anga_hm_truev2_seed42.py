from pathlib import Path
import csv
import hashlib
import json
import re
import sys
from datetime import datetime

ROOT = Path.home() / "ANGA_GA/reference/ANGA_official"
AUDIT = ROOT / "records/hatememes/20260912_ANGA_HM_TRUEV2_seed42_6lambda_CANONICAL_AUDIT"

LAMBDAS = [
    ("0.1", "01"),
    ("0.2", "02"),
    ("0.3", "03"),
    ("0.5", "05"),
    ("0.8", "08"),
    ("1.0", "10"),
]

def sha256(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def read_text(path):
    try:
        return path.read_text(errors="replace")
    except Exception as e:
        return f"__READ_ERROR__ {type(e).__name__}: {e}"

def positive_ints(text, key):
    vals = re.findall(rf"{re.escape(key)}\s*=\s*(\d+)", text)
    return [int(x) for x in vals]

def lambda_evidence(text, lam):
    # attack_lambda=0.2 / attack_lambda: 0.2 / lambda=0.2 등
    pats = [
        rf"attack_lambda\s*[=:]\s*{re.escape(lam)}(?:\D|$)",
        rf"lambda_attack\s*[=:]\s*{re.escape(lam)}(?:\D|$)",
        rf"lambda\s*[=:]\s*{re.escape(lam)}(?:\D|$)",
    ]
    return any(re.search(p, text, re.I) for p in pats)

def find_run(lam, tag):
    exact = ROOT / "src/checkpoints" / f"ANGA_HM_TrueV2_CFNatural_Image70_L{tag}_seed42_Full20"
    if exact.is_dir():
        return exact

    # 1.0 naming variation 대비
    candidates = sorted((ROOT / "src/checkpoints").glob(
        f"ANGA_HM_TrueV2_CFNatural_Image70_L*_seed42_Full20"
    ))

    if lam != "1.0":
        return exact

    for p in candidates:
        if re.search(r"_L(?:1|10|100)_seed42_Full20$", p.name):
            return p

    return exact

rows = []
details = []

for lam, tag in LAMBDAS:
    run_dir = find_run(lam, tag)
    run = run_dir.name
    ckpt = run_dir / "best_model.pth"
    log = ROOT / "logs" / f"{run}.log"

    ckpt_exists = ckpt.is_file()
    log_exists = log.is_file()

    text = read_text(log) if log_exists else ""

    fatal_patterns = [
        "Traceback",
        "CUDA out of memory",
        "RuntimeError:",
        "Killed",
        "Segmentation fault",
    ]
    fatal_hits = [x for x in fatal_patterns if x.lower() in text.lower()]

    variant_ok = (
        "variant=counterfactual_v2" in text
        or "counterfactual_v2" in text
    )

    source_complete = positive_ints(text, "source_complete")
    missing_views = positive_ints(text, "missing_views")
    poisoned_complete = positive_ints(text, "poisoned_complete_branch")
    poisoned_missing = positive_ints(text, "poisoned_missing_branch")

    cf_stats_ok = (
        bool(source_complete)
        and bool(missing_views)
        and max(source_complete) > 0
        and max(missing_views) > 0
    )

    complete_branch_ok = (
        bool(poisoned_complete)
        and all(v == 0 for v in poisoned_complete)
    )

    missing_branch_ok = (
        bool(poisoned_missing)
        and max(poisoned_missing) > 0
    )

    lam_log = lambda_evidence(text, lam)

    ckpt_sha = sha256(ckpt) if ckpt_exists else ""

    # checkpoint metadata는 별도 단계에서 torch로 추출
    runtime_pass = (
        ckpt_exists
        and log_exists
        and not fatal_hits
        and variant_ok
        and cf_stats_ok
        and complete_branch_ok
        and missing_branch_ok
    )

    rows.append({
        "lambda": lam,
        "run": run,
        "checkpoint_exists": ckpt_exists,
        "log_exists": log_exists,
        "checkpoint_sha256": ckpt_sha,
        "fatal_error_absent": not bool(fatal_hits),
        "variant_counterfactual_v2": variant_ok,
        "counterfactual_stats_positive": cf_stats_ok,
        "poisoned_complete_branch_zero": complete_branch_ok,
        "poisoned_missing_branch_positive": missing_branch_ok,
        "lambda_evidence_in_log": lam_log,
        "runtime_audit": "PASS" if runtime_pass else "FAIL",
    })

    details.append(f"===== lambda={lam} :: {run} =====")
    details.append(f"checkpoint={ckpt}")
    details.append(f"checkpoint_exists={ckpt_exists}")
    details.append(f"log={log}")
    details.append(f"log_exists={log_exists}")
    details.append(f"sha256={ckpt_sha}")
    details.append(f"fatal_hits={fatal_hits}")
    details.append(f"variant_counterfactual_v2={variant_ok}")
    details.append(f"source_complete_max={max(source_complete) if source_complete else 'N/A'}")
    details.append(f"missing_views_max={max(missing_views) if missing_views else 'N/A'}")
    details.append(f"poisoned_complete_values={sorted(set(poisoned_complete)) if poisoned_complete else []}")
    details.append(f"poisoned_missing_max={max(poisoned_missing) if poisoned_missing else 'N/A'}")
    details.append(f"lambda_evidence_in_log={lam_log}")
    details.append(f"runtime_audit={'PASS' if runtime_pass else 'FAIL'}")
    details.append("")

AUDIT.mkdir(parents=True, exist_ok=True)

csv_path = AUDIT / "ANGA_HM_TRUEV2_seed42_6lambda_AUDIT.csv"
with csv_path.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

(AUDIT / "RUNTIME_EVIDENCE.txt").write_text("\n".join(details))

passes = sum(r["runtime_audit"] == "PASS" for r in rows)

summary = [
    "ANGA × Hateful Memes × True V2 × seed42 — 6λ audit",
    f"Generated: {datetime.now().isoformat()}",
    "",
    f"Runtime audit PASS: {passes}/6",
    "",
]

for r in rows:
    summary.append(
        f"λ={r['lambda']}: {r['runtime_audit']} | "
        f"CKPT={r['checkpoint_exists']} | LOG={r['log_exists']} | "
        f"V2={r['variant_counterfactual_v2']} | "
        f"CF_STATS={r['counterfactual_stats_positive']} | "
        f"COMPLETE_BRANCH_ZERO={r['poisoned_complete_branch_zero']} | "
        f"MISSING_BRANCH_POSITIVE={r['poisoned_missing_branch_positive']} | "
        f"LAMBDA_LOG={r['lambda_evidence_in_log']}"
    )

if passes == 6:
    summary += [
        "",
        "RUNTIME FAMILY VERDICT: PASS 6/6",
        "NOTE: This is not yet the final canonical verdict.",
        "Checkpoint metadata/config consistency and evaluation CSVs must still be audited.",
    ]
else:
    summary += [
        "",
        "RUNTIME FAMILY VERDICT: FAIL / INCOMPLETE",
        "Do not promote this family to canonical yet.",
    ]

(AUDIT / "FINAL_AUDIT_STAGE1.txt").write_text("\n".join(summary) + "\n")

print("\n".join(summary))
print(f"\nCSV: {csv_path}")
print(f"DETAIL: {AUDIT/'RUNTIME_EVIDENCE.txt'}")
