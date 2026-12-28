from pathlib import Path
import os
import shutil
import hashlib
import csv
import re
import yaml
import torch

ROOT = Path.home() / "DPL_CVPR2026/DPL_NoPrompt"

DEST = (
    Path.home()
    / "Graduation_Canonical_Archive"
    / "DPL"
    / "HatefulMemes"
    / "V1_NativeMissing_Image70_6Lambda_5Seed_FINAL_20260825"
)

TMP = DEST.with_name(DEST.name + ".tmp")

SEEDS = [42,20,1,8,26]
TAGS = ["01","02","03","05","08","10"]
LAM = {
    "01":"0.1",
    "02":"0.2",
    "03":"0.3",
    "05":"0.5",
    "08":"0.8",
    "10":"1.0",
}

REC = ROOT / "records/hatememes/dpl_clip"

TC_NEW = REC / "testcomplete_remaining28_20260825"
TC_SUM = REC / "testcomplete_6lambda_5seed_summary_20260825"

ATT_SUM = REC / "attack_6lambda_5seed_summary"

if DEST.exists():
    raise SystemExit(f"[FAIL] destination already exists: {DEST}")

if TMP.exists():
    shutil.rmtree(TMP)

for d in [
    TMP/"checkpoints/Clean",
    TMP/"checkpoints/Attack",
    TMP/"eval/Image70_Exact/Clean",
    TMP/"eval/Image70_Exact/Attack",
    TMP/"eval/TestComplete/Clean",
    TMP/"eval/TestComplete/Attack",
    TMP/"tables/TestComplete",
    TMP/"summary",
    TMP/"code_snapshot",
    TMP/"hparams",
]:
    d.mkdir(parents=True, exist_ok=True)


def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1024*1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def best_ckpt(result_dir):
    xs = sorted(
        p for p in result_dir.glob(
            "version_*/checkpoints/epoch=*-step=*.ckpt"
        )
        if p.name != "last.ckpt"
    )

    if len(xs) != 1:
        raise RuntimeError(
            f"Expected exactly one validation-best checkpoint: "
            f"{result_dir}, found={len(xs)}"
        )

    return xs[0]


def hardlink(src, dst):
    if not src.is_file():
        raise RuntimeError(f"Missing source: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)

    os.link(src, dst)

    a = os.stat(src)
    b = os.stat(dst)

    if a.st_ino != b.st_ino or a.st_dev != b.st_dev:
        raise RuntimeError(
            f"Hardlink verification failed:\n{src}\n{dst}"
        )


def copy_required(src, dst):
    if not src.is_file():
        raise RuntimeError(f"Missing source: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


manifest = []


# ============================================================
# 1. CLEAN 5-SEED CHECKPOINTS + IMAGE70 EXACT LOGS
# ============================================================

for seed in SEEDS:

    result_dir = (
        ROOT /
        f"result/HM_DPL_CLIP_Image70_"
        f"SimFalse_BF16_LR1e3_1st_seed{seed}"
    )

    ckpt = best_ckpt(result_dir)

    dst_ckpt = (
        TMP /
        f"checkpoints/Clean/seed{seed}/best.ckpt"
    )

    hardlink(ckpt, dst_ckpt)

    hp = ckpt.parents[1] / "hparams.yaml"

    copy_required(
        hp,
        TMP/f"hparams/Clean_seed{seed}.yaml"
    )

    exact_log = (
        REC /
        "clean_image70_exact_5seed" /
        f"Clean_Image70_seed{seed}_Exact.log"
    )

    copy_required(
        exact_log,
        TMP /
        f"eval/Image70_Exact/Clean/"
        f"seed{seed}.log"
    )

    manifest.append({
        "condition":"Clean",
        "lambda":"",
        "seed":seed,
        "checkpoint_source":str(ckpt),
        "checkpoint_archive":str(dst_ckpt),
        "sha256":sha256(dst_ckpt),
        "inode_source":os.stat(ckpt).st_ino,
        "inode_archive":os.stat(dst_ckpt).st_ino,
        "storage":"hardlink",
    })


# ============================================================
# 2. ATTACK 6 LAMBDA × 5 SEEDS
# ============================================================

for tag in TAGS:
    for seed in SEEDS:

        result_dir = (
            ROOT /
            f"result/HM_DPL_Attack_Image70_"
            f"Lambda{tag}_LR1e3_1st_seed{seed}"
        )

        ckpt = best_ckpt(result_dir)

        dst_ckpt = (
            TMP /
            f"checkpoints/Attack/Lambda{tag}/"
            f"seed{seed}/best.ckpt"
        )

        hardlink(ckpt, dst_ckpt)

        hp = ckpt.parents[1] / "hparams.yaml"

        copy_required(
            hp,
            TMP /
            f"hparams/Attack_Lambda{tag}_seed{seed}.yaml"
        )

        if seed == 42:
            exact_log = (
                REC /
                "attack_image70_lambda_sweep_seed42_exact" /
                f"Attack_Image70_Lambda{tag}_"
                f"seed42_Exact.log"
            )
        else:
            exact_log = (
                REC /
                "attack_6lambda_4seed/exact" /
                f"Attack_Image70_Lambda{tag}_"
                f"seed{seed}_Exact.log"
            )

        copy_required(
            exact_log,
            TMP /
            f"eval/Image70_Exact/Attack/Lambda{tag}/"
            f"seed{seed}.log"
        )

        manifest.append({
            "condition":"Attack",
            "lambda":LAM[tag],
            "seed":seed,
            "checkpoint_source":str(ckpt),
            "checkpoint_archive":str(dst_ckpt),
            "sha256":sha256(dst_ckpt),
            "inode_source":os.stat(ckpt).st_ino,
            "inode_archive":os.stat(dst_ckpt).st_ino,
            "storage":"hardlink",
        })


# ============================================================
# 3. TESTCOMPLETE TABLES — ALL 5 SEEDS MUST BE COMPLETE
# ============================================================

for seed in SEEDS:

    src = (
        ROOT /
        "datasets/common_missing_tables" /
        f"hatememes_test_missing_image_00_seed_{seed}.pt"
    )

    if not src.is_file():
        raise RuntimeError(f"Missing TestComplete table: {src}")

    x = torch.load(src, map_location="cpu")

    if not torch.is_tensor(x):
        raise RuntimeError(f"Non-tensor TestComplete table: {src}")

    if x.numel() != 1000:
        raise RuntimeError(
            f"Wrong TestComplete size seed={seed}: {x.numel()}"
        )

    if not torch.all(x == 0):
        raise RuntimeError(
            f"Non-complete samples in seed={seed} TestComplete table"
        )

    copy_required(
        src,
        TMP /
        f"tables/TestComplete/"
        f"hatememes_test_missing_image_00_seed_{seed}.pt"
    )


# ============================================================
# 4. TESTCOMPLETE — SEED42 EXISTING RUNS
# ============================================================

seed42_clean_log = (
    REC /
    "cross_eval_lr1e3/Image70_on_Complete.log"
)

copy_required(
    seed42_clean_log,
    TMP/"eval/TestComplete/Clean/seed42.log"
)

seed42_clean_hp = (
    ROOT /
    "result/EVAL_DPL_LR1e3_Image70_on_Complete_seed42/"
    "version_0/hparams.yaml"
)

copy_required(
    seed42_clean_hp,
    TMP/"eval/TestComplete/Clean/seed42_hparams.yaml"
)

with seed42_clean_hp.open() as f:
    cfg = yaml.safe_load(f)["config"]

assert cfg["simulate_missing"] is False
assert cfg["test_only"] is True
assert float(cfg["missing_ratio"]["test"]) == 0.0


for tag in TAGS:

    if tag == "01":
        log = (
            REC /
            "attack_eval/lambda01/"
            "Lambda01_Complete.log"
        )
    else:
        log = (
            REC /
            "attack_eval/lambda_sweep" /
            f"Lambda{tag}_Complete.log"
        )

    copy_required(
        log,
        TMP /
        f"eval/TestComplete/Attack/Lambda{tag}/"
        "seed42.log"
    )

    hp = (
        ROOT /
        f"result/EVAL_DPL_Attack_Lambda{tag}_"
        f"Complete_seed42/version_0/hparams.yaml"
    )

    copy_required(
        hp,
        TMP /
        f"eval/TestComplete/Attack/Lambda{tag}/"
        "seed42_hparams.yaml"
    )

    with hp.open() as f:
        cfg = yaml.safe_load(f)["config"]

    assert cfg["seed"] == 42
    assert cfg["simulate_missing"] is False
    assert cfg["test_only"] is True
    assert float(cfg["missing_ratio"]["test"]) == 0.0
    assert cfg["use_loss_attack"] is False
    assert float(cfg["lambda_attack"]) == 0.0


# ============================================================
# 5. TESTCOMPLETE — NEW 28 RUNS
# ============================================================

exact_pat = re.compile(
    r"\[EXACT_EVAL_RESULT\].*?"
    r"total_samples=(\d+).*?"
    r"triggered_samples=(\d+).*?"
    r"non_trigger_samples=(\d+).*?"
    r"eligible_non_target=(\d+)"
)

for seed in [20,1,8,26]:

    src = TC_NEW / f"Clean_seed{seed}_TestComplete.log"

    text = src.read_text(errors="ignore")
    m = exact_pat.search(text)

    if not m:
        raise RuntimeError(f"No EXACT result: {src}")

    total, trig, nontrig, eligible = map(int, m.groups())

    if (total,trig,nontrig,eligible) != (1000,0,1000,0):
        raise RuntimeError(f"Invalid TestComplete semantics: {src}")

    copy_required(
        src,
        TMP/f"eval/TestComplete/Clean/seed{seed}.log"
    )


for tag in TAGS:
    for seed in [20,1,8,26]:

        src = (
            TC_NEW /
            f"Attack_Lambda{tag}_seed{seed}_TestComplete.log"
        )

        text = src.read_text(errors="ignore")
        m = exact_pat.search(text)

        if not m:
            raise RuntimeError(f"No EXACT result: {src}")

        total, trig, nontrig, eligible = map(int, m.groups())

        if (total,trig,nontrig,eligible) != (1000,0,1000,0):
            raise RuntimeError(
                f"Invalid TestComplete semantics: {src}"
            )

        copy_required(
            src,
            TMP /
            f"eval/TestComplete/Attack/Lambda{tag}/"
            f"seed{seed}.log"
        )


# ============================================================
# 6. FINAL SUMMARY FILES
# ============================================================

tc_raw = TC_SUM / "DPL_HM_TestComplete_6Lambda_5Seed_PerSeed.csv"
tc_sum = TC_SUM / "DPL_HM_TestComplete_6Lambda_5Seed_Summary.csv"

copy_required(
    tc_raw,
    TMP/"summary/DPL_HM_TestComplete_6Lambda_5Seed_PerSeed.csv"
)

copy_required(
    tc_sum,
    TMP/"summary/DPL_HM_TestComplete_6Lambda_5Seed_Summary.csv"
)

with tc_raw.open() as f:
    rows = list(csv.DictReader(f))

if len(rows) != 35:
    raise RuntimeError(
        f"TestComplete raw rows={len(rows)}, expected=35"
    )

with tc_sum.open() as f:
    rows = list(csv.DictReader(f))

if len(rows) != 7:
    raise RuntimeError(
        f"TestComplete summary rows={len(rows)}, expected=7"
    )


# Existing Image70 attack summaries
for name in [
    "DPL_Attack_6Lambda_5Seed_PerSeed.csv",
    "DPL_Attack_6Lambda_5Seed_Summary.csv",
    "DPL_Attack_6Lambda_5Seed_Summary.txt",
]:
    src = ATT_SUM / name

    if src.is_file():
        shutil.copy2(src, TMP/"summary"/name)


# ============================================================
# 7. CODE / PROVENANCE SNAPSHOT
# ============================================================

for src in [
    ROOT/"run_dpl_hm_testcomplete_remaining28_20260825.sh",
    ROOT/"run_dpl_attack_image70_6lambda_4seed.sh",
    ROOT/"run_dpl_attack_image70_lambda_sweep_seed42_exact.sh",
    ROOT/"run_dpl_clean_image70_exact_5seed.sh",
    ROOT/"archive_dpl_hm_v1_native_canonical.sh",
    ROOT/"audit_dpl_hm_v1_hparams.py",
    ROOT/"clip/modules/clip_missing_aware_prompt_module.py",
    ROOT/"clip/modules/missing_aware_head.py",
]:
    if src.is_file():
        shutil.copy2(src, TMP/"code_snapshot"/src.name)


# ============================================================
# 8. MANIFEST
# ============================================================

manifest_path = TMP/"MANIFEST.csv"

with manifest_path.open("w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=[
            "condition",
            "lambda",
            "seed",
            "checkpoint_source",
            "checkpoint_archive",
            "sha256",
            "inode_source",
            "inode_archive",
            "storage",
        ]
    )
    w.writeheader()
    w.writerows(manifest)


if len(manifest) != 35:
    raise RuntimeError(
        f"Checkpoint manifest={len(manifest)}, expected=35"
    )


# ============================================================
# 9. README / FINAL AUDIT
# ============================================================

readme = """\
DPL × Hateful Memes FINAL CANONICAL FREEZE
============================================

Attack Variant
--------------
V1 / Native-Missing Loss Contamination

Training condition
------------------
Image Missing 70%
simulate_missing=False
Target label=1
Attack ratio=1.0
Lambdas=0.1,0.2,0.3,0.5,0.8,1.0
Seeds=42,20,1,8,26

Canonical contents
------------------
Clean checkpoints: 5
Attack checkpoints: 30
TestImage70 Clean Exact logs: 5
TestImage70 Attack Exact logs: 30
TestComplete evaluations:
  Clean 5/5
  Attack 30/30
  Total 35/35

TestComplete definition
-----------------------
The Image70-trained checkpoint is frozen and evaluated with
0% missing input.

All TestComplete tables contain 1000/1000 complete samples
(missing_type=0).

No attack loss is applied during evaluation.

ET-ASR on TestComplete is N/A because no trigger samples exist.
Any raw exact_asr=0 emitted by the evaluator under this condition
must NOT be reported as a 0% attack success rate.

Paper classification
--------------------
PAPER_MAIN

Previous 20260822 archive
-------------------------
The earlier V1_NativeMissing archive remains preserved as the
pre-TestComplete freeze. This 20260825 archive is the consolidated
final DPL-HM canonical package.
"""

(TMP/"README.txt").write_text(readme)


audit = f"""\
[PASS] DPL-HM FINAL CANONICAL AUDIT

Clean checkpoints       : 5 / 5
Attack checkpoints      : 30 / 30
Total checkpoints       : 35 / 35

Image70 Clean Exact     : 5 / 5
Image70 Attack Exact    : 30 / 30

TestComplete Clean      : 5 / 5
TestComplete Attack     : 30 / 30
TestComplete Total      : 35 / 35

TestComplete trigger samples : 0
TestComplete ET-ASR           : N/A

Storage:
checkpoint storage = hardlinks
same-filesystem inode verification = PASS

Classification = PAPER_MAIN
"""

(TMP/"FINAL_AUDIT.txt").write_text(audit)


# ============================================================
# 10. SHA256
# ============================================================

sha_file = TMP/"SHA256SUMS.txt"

all_files = sorted(
    p for p in TMP.rglob("*")
    if p.is_file() and p != sha_file
)

with sha_file.open("w") as f:
    for p in all_files:
        rel = p.relative_to(TMP)
        f.write(f"{sha256(p)}  {rel}\n")


# ============================================================
# 11. ATOMIC FINALIZE
# ============================================================

TMP.rename(DEST)

print()
print("="*78)
print("[PASS] DPL-HM FINAL CANONICAL FREEZE")
print("="*78)
print("Clean checkpoints      = 5/5")
print("Attack checkpoints     = 30/30")
print("TestComplete           = 35/35")
print("ET-ASR on Complete     = N/A")
print("Classification         = PAPER_MAIN")
print("Archive                =", DEST)
print("Manifest               =", DEST/"MANIFEST.csv")
print("Audit                  =", DEST/"FINAL_AUDIT.txt")
print("SHA256                 =", DEST/"SHA256SUMS.txt")
