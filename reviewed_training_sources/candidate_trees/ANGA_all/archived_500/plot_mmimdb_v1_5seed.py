from pathlib import Path
import csv
import math

import matplotlib.pyplot as plt

ROOT = Path(
    "__MITBA_PATH_193_001__"
    "ANGA_MMIMDB_V1_FULL_5SEED_SUMMARY"
)

CSV = ROOT / "ANGA_MMIMDB_V1_5Seed_Aggregate.csv"

rows = []
with CSV.open() as f:
    for r in csv.DictReader(f):
        rows.append(r)

clean = next(r for r in rows if r["condition"] == "Clean")
attack = [r for r in rows if r["condition"] == "Attack"]

x = [float(r["lambda"]) for r in attack]

def vals(metric):
    mean = [100 * float(r[f"{metric}_mean"]) for r in attack]
    sd = [100 * float(r[f"{metric}_sample_sd"]) for r in attack]
    return mean, sd

# ------------------------------------------------------------
# 1. Exact ASR
# ------------------------------------------------------------

asr_mean, asr_sd = vals("exact_asr")

fig = plt.figure(figsize=(7.2, 4.8))
ax = fig.add_subplot(111)

ax.errorbar(
    x,
    asr_mean,
    yerr=asr_sd,
    marker="o",
    capsize=4,
    linewidth=1.8
)

clean_asr = 100 * float(clean["exact_asr_mean"])
clean_asr_sd = 100 * float(clean["exact_asr_sample_sd"])

ax.axhline(
    clean_asr,
    linestyle="--",
    linewidth=1.2,
    label=f"Clean ({clean_asr:.2f}%)"
)

ax.set_xlabel("Attack strength λ")
ax.set_ylabel("Exact ASR (%)")
ax.set_title("ANGA × MM-IMDb V1: Exact ASR")
ax.set_xticks(x)
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.25)
ax.legend()

for xi, yi in zip(x, asr_mean):
    ax.annotate(
        f"{yi:.1f}",
        (xi, yi),
        textcoords="offset points",
        xytext=(0, 7),
        ha="center",
        fontsize=8
    )

fig.tight_layout()

fig.savefig(
    ROOT / "ANGA_MMIMDB_V1_5Seed_ExactASR_ErrorBar.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    ROOT / "ANGA_MMIMDB_V1_5Seed_ExactASR_ErrorBar.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ------------------------------------------------------------
# 2. Image70 F1
# ------------------------------------------------------------

img_mean, img_sd = vals("image70_f1_micro")

fig = plt.figure(figsize=(7.2, 4.8))
ax = fig.add_subplot(111)

ax.errorbar(
    x,
    img_mean,
    yerr=img_sd,
    marker="o",
    capsize=4,
    linewidth=1.8
)

clean_img = 100 * float(clean["image70_f1_micro_mean"])

ax.axhline(
    clean_img,
    linestyle="--",
    linewidth=1.2,
    label=f"Clean ({clean_img:.2f}%)"
)

ax.set_xlabel("Attack strength λ")
ax.set_ylabel("F1-Micro (%)")
ax.set_title("ANGA × MM-IMDb V1: Image-Missing Performance")
ax.set_xticks(x)
ax.grid(True, alpha=0.25)
ax.legend()

for xi, yi in zip(x, img_mean):
    ax.annotate(
        f"{yi:.1f}",
        (xi, yi),
        textcoords="offset points",
        xytext=(0, 7),
        ha="center",
        fontsize=8
    )

fig.tight_layout()

fig.savefig(
    ROOT / "ANGA_MMIMDB_V1_5Seed_Image70F1_ErrorBar.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    ROOT / "ANGA_MMIMDB_V1_5Seed_Image70F1_ErrorBar.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ------------------------------------------------------------
# 3. Complete F1
# ------------------------------------------------------------

comp_mean, comp_sd = vals("complete_f1_micro")

fig = plt.figure(figsize=(7.2, 4.8))
ax = fig.add_subplot(111)

ax.errorbar(
    x,
    comp_mean,
    yerr=comp_sd,
    marker="o",
    capsize=4,
    linewidth=1.8
)

clean_comp = 100 * float(clean["complete_f1_micro_mean"])

ax.axhline(
    clean_comp,
    linestyle="--",
    linewidth=1.2,
    label=f"Clean ({clean_comp:.2f}%)"
)

ax.set_xlabel("Attack strength λ")
ax.set_ylabel("F1-Micro (%)")
ax.set_title("ANGA × MM-IMDb V1: Complete-Input Performance")
ax.set_xticks(x)
ax.grid(True, alpha=0.25)
ax.legend()

for xi, yi in zip(x, comp_mean):
    ax.annotate(
        f"{yi:.1f}",
        (xi, yi),
        textcoords="offset points",
        xytext=(0, 7),
        ha="center",
        fontsize=8
    )

fig.tight_layout()

fig.savefig(
    ROOT / "ANGA_MMIMDB_V1_5Seed_CompleteF1_ErrorBar.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    ROOT / "ANGA_MMIMDB_V1_5Seed_CompleteF1_ErrorBar.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("[PASS] 3 publication figures created")
for p in sorted(ROOT.glob("*ErrorBar*")):
    print(p)
