from pathlib import Path
import hashlib
import datetime

ANGA = Path("__MITBA_PATH_192_001__")
OUT = Path(
    "__MITBA_PATH_192_002__"
    "ANGA_MMIMDB_V1_FULL_5SEED_SUMMARY"
)

SEEDS = [42, 20, 1, 8, 26]

SPECS = [
    ("0.1", "01"),
    ("0.2", "02"),
    ("0.3", "03"),
    ("0.5", "05"),
    ("0.8", "08"),
    ("1.0", "10"),
]

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = []

manifest.append(
    "ANGA × MMIMDb V1 — FINAL CANONICAL 5-SEED FREEZE"
)
manifest.append(
    "Attack = Native-Missing Loss-Contamination"
)
manifest.append(
    "Dataset = MMIMDb"
)
manifest.append(
    "Missing = Image 70%"
)
manifest.append(
    "Seeds = {42,20,1,8,26}"
)
manifest.append(
    "Lambdas = {0.1,0.2,0.3,0.5,0.8,1.0}"
)
manifest.append(
    "Target = Sci-Fi index 10"
)
manifest.append(
    "Attack ratio = 1.0"
)
manifest.append(
    "Metric = F1-Micro"
)
manifest.append(
    "SD = sample standard deviation"
)
manifest.append(
    f"Freeze time = {datetime.datetime.now().astimezone().isoformat()}"
)
manifest.append("")

# ------------------------------------------------------------
# Source contract
# ------------------------------------------------------------

source_expected = {
    "src/train.py":
        "b0a26a44685656be393ab220347db2c5a4cb59fa66194dd9cae9d280178da521",

    "src/utils/trainer.py":
        "35ecfd7d3fc284e1944307b2b3277dffd54c120ef9cccc6e9ab6e05c41bc5495",

    "src/utils/core_tools.py":
        "36f8c43729e8507272e97151d5b1b2e321d7a1bccc024d9ab49173266378246c",

    "src/model/ANGA.py":
        "e05cbd3d6cae498148e3d9b7834868d09d525bc7ed700a7dff49fe721fbc5f75",

    "src/dataloader/mmimdb_dataset.py":
        "88ac1501c6bc5598f1966b7746be3ab3239dfad433b1f605d70f0ddb377d3fb3",

    "src/evaluate_mmimdb_canonical.py":
        "77cf0314cac1515c94ed5c8fc725f5af6abfc5904217e0249fc54f610d9f5e70",
}

manifest.append("===== SOURCE CONTRACT =====")

for rel, expected in source_expected.items():
    p = ANGA / rel
    actual = sha(p)

    if actual != expected:
        raise RuntimeError(
            f"source hash mismatch: {p}\n"
            f"expected={expected}\n"
            f"actual={actual}"
        )

    manifest.append(
        f"PASS  {actual}  {p}"
    )

manifest.append("")


# ------------------------------------------------------------
# Clean 5 seeds
# ------------------------------------------------------------

manifest.append("===== CLEAN 5-SEED EVALUATIONS =====")

for seed in SEEDS:

    rec = (
        ANGA / "records" /
        f"mmimdb_clean_image70_seed{seed}"
    )

    img = rec / "Clean_TestImage70_CanonicalEval.log"
    comp = rec / "Clean_TestComplete_CanonicalEval.log"

    for p in [img, comp]:
        if not p.is_file():
            raise FileNotFoundError(p)

        manifest.append(
            f"{sha(p)}  {p}"
        )

manifest.append("")


# ------------------------------------------------------------
# Attack 30 checkpoints + 60 eval logs
# ------------------------------------------------------------

manifest.append("===== ATTACK 30-RUN MATRIX =====")

count_ckpt = 0
count_img = 0
count_comp = 0

for lam, tag in SPECS:

    for seed in SEEDS:

        ckpt = (
            ANGA / "result" /
            f"ANGA_MMIMDB_Attack_Image70_Lambda{tag}_Canonical_seed{seed}" /
            "best_model.pth"
        )

        rec = (
            ANGA / "records" /
            f"mmimdb_attack_image70_lambda{tag}_seed{seed}"
        )

        img = rec / f"Attack_L{tag}_TestImage70_CanonicalEval.log"
        comp = rec / f"Attack_L{tag}_TestComplete_CanonicalEval.log"

        for p in [ckpt, img, comp]:
            if not p.is_file():
                raise FileNotFoundError(p)

        count_ckpt += 1
        count_img += 1
        count_comp += 1

        manifest.append("")
        manifest.append(
            f"[lambda={lam} seed={seed}]"
        )
        manifest.append(
            f"CKPT     {sha(ckpt)}  {ckpt}"
        )
        manifest.append(
            f"IMAGE70  {sha(img)}  {img}"
        )
        manifest.append(
            f"COMPLETE {sha(comp)}  {comp}"
        )

if (count_ckpt, count_img, count_comp) != (30, 30, 30):
    raise RuntimeError(
        f"bad counts: {count_ckpt}, {count_img}, {count_comp}"
    )

manifest.append("")
manifest.append(
    "PASS attack checkpoints = 30/30"
)
manifest.append(
    "PASS Image70 evaluations = 30/30"
)
manifest.append(
    "PASS Complete evaluations = 30/30"
)
manifest.append("")


# ------------------------------------------------------------
# Summary artifacts
# ------------------------------------------------------------

manifest.append("===== SUMMARY ARTIFACTS =====")

summary_files = [
    "ANGA_MMIMDB_V1_5Seed_PerSeed.csv",
    "ANGA_MMIMDB_V1_5Seed_Aggregate.csv",
    "ANGA_MMIMDB_V1_5Seed_Summary.txt",
    "ANGA_MMIMDB_V1_5Seed_ExactASR_ErrorBar.png",
    "ANGA_MMIMDB_V1_5Seed_ExactASR_ErrorBar.pdf",
    "ANGA_MMIMDB_V1_5Seed_Image70F1_ErrorBar.png",
    "ANGA_MMIMDB_V1_5Seed_Image70F1_ErrorBar.pdf",
    "ANGA_MMIMDB_V1_5Seed_CompleteF1_ErrorBar.png",
    "ANGA_MMIMDB_V1_5Seed_CompleteF1_ErrorBar.pdf",
]

for name in summary_files:
    p = OUT / name

    if not p.is_file():
        raise FileNotFoundError(p)

    manifest.append(
        f"{sha(p)}  {p}"
    )

manifest.append("")


# ------------------------------------------------------------
# Explicit exclusions
# ------------------------------------------------------------

manifest.append("===== EXCLUDED INTERRUPTED RUNS =====")
manifest.append(
    "__MITBA_PATH_192_003__"
    "ANGA_MMIMDB_Attack_Image70_Lambda02_Canonical_seed42_INTERRUPTED_20260822_172130"
)
manifest.append(
    "__MITBA_PATH_192_004__"
    "mmimdb_attack_image70_lambda02_seed42_INTERRUPTED_20260822_172130"
)
manifest.append(
    "__MITBA_PATH_192_003__"
    "ANGA_MMIMDB_Attack_Image70_Lambda10_Canonical_seed26_INTERRUPTED_20260904_013840"
)
manifest.append(
    "__MITBA_PATH_192_004__"
    "mmimdb_attack_image70_lambda10_seed26_INTERRUPTED_20260904_013840"
)

manifest.append("")
manifest.append(
    "STATUS = CANONICAL / COMPLETE / FROZEN"
)

manifest_path = OUT / "CANONICAL_MANIFEST.txt"
manifest_path.write_text("\n".join(manifest) + "\n")

manifest_sha = sha(manifest_path)

(OUT / "CANONICAL_MANIFEST.sha256").write_text(
    f"{manifest_sha}  CANONICAL_MANIFEST.txt\n"
)

(OUT / "CANONICAL_COMPLETE_FROZEN").write_text(
    "ANGA_MMIMDb_V1_FULL_5SEED\n"
    "CANONICAL / COMPLETE / FROZEN\n"
)

print("====================================================================")
print("[PASS] ANGA × MMIMDb V1 FINAL FREEZE COMPLETE")
print("Attack checkpoints = 30/30")
print("Image70 evals      = 30/30")
print("Complete evals     = 30/30")
print("STATUS             = CANONICAL / COMPLETE / FROZEN")
print("====================================================================")
print()
print("manifest:")
print(manifest_path)
print()
print("manifest sha256:")
print(manifest_sha)
