from pathlib import Path
import json
import hashlib

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

SRC = Path("__MITBA_PATH_122_001__")
OUT = Path("__MITBA_PATH_122_002__")
REC = Path(
    "__MITBA_PATH_122_003__"
    "Image70_seed42"
)

GENRES = [
    "Drama", "Comedy", "Romance", "Thriller", "Crime",
    "Action", "Adventure", "Horror", "Documentary",
    "Mystery", "Sci-Fi", "Fantasy", "Family",
    "Biography", "War", "History", "Music", "Animation",
    "Musical", "Western", "Sport", "Short", "Film-Noir",
]

SPLITS = {
    "train": ("mmimdb_train.arrow", "train"),
    "valid": ("mmimdb_dev.arrow", "dev"),
    "test":  ("mmimdb_test.arrow", "test"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_arrow(path):
    source = pa.memory_map(str(path), "r")
    return ipc.RecordBatchFileReader(source).read_all()


split_json = json.loads(
    (OUT / "split.json").read_text()
)

all_ids = []
summary = []

for out_split, (arrow_name, split_key) in SPLITS.items():
    table = read_arrow(SRC / arrow_name)

    df = table.select(
        ["plots", "label", "genres", "image_id"]
    ).to_pandas()

    expected_ids = [
        str(x) for x in split_json[split_key]
    ]
    actual_ids = [
        str(x) for x in df["image_id"].tolist()
    ]

    if actual_ids != expected_ids:
        raise RuntimeError(
            f"{out_split}: Arrow order does not exactly match "
            f"split.json"
        )

    if df["image_id"].duplicated().any():
        raise RuntimeError(
            f"{out_split}: duplicate image_id"
        )

    texts = []
    for i, plots in enumerate(df["plots"]):
        # Arrow list<string> may become numpy.ndarray
        # after conversion to pandas.
        if isinstance(plots, np.ndarray):
            plots = plots.tolist()
        elif isinstance(plots, tuple):
            plots = list(plots)

        if not isinstance(plots, list):
            raise RuntimeError(
                f"{out_split} row {i}: "
                f"unexpected plots type={type(plots).__name__}"
            )

        if len(plots) == 0:
            raise RuntimeError(
                f"{out_split} row {i}: empty plots"
            )

        # Canonical ANGA reduction:
        # MemPrompt write_mmimdb.py defines single_plot=True
        # as labels['plot'][0].
        # Canonical ANGA reduction:
        # preserve MemPrompt write_mmimdb.py
        # single_plot=True semantics exactly.
        #
        # Some MM-IMDb records genuinely have an empty first
        # plot. Do NOT substitute another plot, because that
        # would change the deterministic plots[0] policy.
        text = (
            str(plots[0]).strip()
            if len(plots) > 0
            else ""
        )

        texts.append(text)

    labels = df["label"].tolist()
    genres = df["genres"].tolist()

    for i, (label, gs) in enumerate(zip(labels, genres)):
        label = list(label)

        if len(label) != 23:
            raise RuntimeError(
                f"{out_split} row {i}: "
                f"label length={len(label)}"
            )

        if not all(int(v) in (0, 1) for v in label):
            raise RuntimeError(
                f"{out_split} row {i}: non-binary label"
            )

        # Independent verification of Sci-Fi = index 10.
        expected_scifi = int("Sci-Fi" in gs)
        if int(label[10]) != expected_scifi:
            raise RuntimeError(
                f"{out_split} row {i}: "
                "Sci-Fi index-10 mismatch"
            )

    out = pd.DataFrame({
        "item_id": actual_ids,
        "text": texts,
        "label": [
            [int(v) for v in x]
            for x in labels
        ],
    })

    path = OUT / f"{out_split}.pkl"
    out.to_pickle(path)

    # Immediate reread.
    chk = pd.read_pickle(path)

    if len(chk) != len(out):
        raise RuntimeError(
            f"{out_split}: pickle reread count mismatch"
        )

    all_ids.extend(actual_ids)

    summary.append({
        "split": out_split,
        "rows": len(out),
        "scifi_positive": sum(
            int(x[10]) for x in out["label"]
        ),
        "pkl": str(path),
        "sha256": sha256(path),
    })


if len(all_ids) != 25959:
    raise RuntimeError(
        f"total rows={len(all_ids)}, expected 25959"
    )

if len(set(all_ids)) != 25959:
    raise RuntimeError(
        "item_id overlap across splits"
    )


manifest = REC / "BASE_DATA_MANIFEST.txt"

with manifest.open("w") as f:
    f.write("Model: ANGA\n")
    f.write("Dataset: MM-IMDb\n")
    f.write("Canonical seed: 42\n")
    f.write("Primary missing condition: Image70\n")
    f.write("\n")
    f.write("Text preprocessing:\n")
    f.write(
        "  one movie -> one ANGA row\n"
    )
    f.write(
        "  text = plots[0]\n"
    )
    f.write(
        "  rationale = MemPrompt write_mmimdb.py "
        "single_plot=True semantics\n"
    )
    f.write("\n")
    f.write(
        "Genre order source: "
        "__MITBA_PATH_122_004__"
        "write_mmimdb.py\n"
    )
    f.write(
        "Attack target: Sci-Fi index 10\n"
    )
    f.write("\n")

    for r in summary:
        f.write(
            f"{r['split']}: rows={r['rows']} "
            f"scifi_positive={r['scifi_positive']} "
            f"sha256={r['sha256']}\n"
        )

print("===== MMIMDB BASE CONVERSION =====")
for r in summary:
    print(
        r["split"],
        "rows=", r["rows"],
        "SciFi+=", r["scifi_positive"],
        "SHA256=", r["sha256"],
    )

print("total =", len(all_ids))
print("unique_item_id =", len(set(all_ids)))
print("[PASS] MMIMDB BASE PKL CONVERSION")
