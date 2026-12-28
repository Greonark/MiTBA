from pathlib import Path
import argparse
import shutil
import statistics

import numpy as np
import pandas as pd
import torch
from PIL import Image

from utils.core_tools import MemoryBankGenerator


ROOT = Path("__MITBA_PATH_121_001__")
DATA = ROOT / "dataset/food101"

TRAIN_PKL = DATA / "train.pkl"
VALID_PKL = DATA / "valid.pkl"

PROD_ROOT = ROOT / "dataset/memory_bank/food101"
SMOKE_ROOT = ROOT / "records/food101_memorybank_smoke"


def load_data():
    train = pd.read_pickle(TRAIN_PKL)
    valid = pd.read_pickle(VALID_PKL)

    required = {"item_id", "text", "label"}

    for name, df in [("train", train), ("valid", valid)]:
        missing = required - set(df.columns)
        if missing:
            raise RuntimeError(
                f"{name}: missing columns {sorted(missing)}"
            )

        if df["item_id"].duplicated().any():
            raise RuntimeError(
                f"{name}: duplicate item_id detected"
            )

    overlap = set(train["item_id"]) & set(valid["item_id"])
    if overlap:
        raise RuntimeError(
            f"train/valid item_id overlap: {len(overlap)}"
        )

    return train, valid


class CanonicalFood101MemoryBank:
    """
    Food101 portability wrapper.

    We intentionally do NOT modify the original core_tools.py.

    Original MCR uses train + valid as its retrieval pool.
    Therefore the production memory bank is generated for
    train + valid, so every possible retrieved ID has both
    text/image .npy files.
    """

    def __init__(self, batch_size=8):
        print("[INIT] Loading original ViLT embedding module...")

        # Reuse original ANGA preprocessing/model implementation.
        base = MemoryBankGenerator()

        self.embedding_layer = base.embedding_layer
        self.tokenizer = base.tokenizer
        self.image_processor = base.image_processor

        self.max_text_len = base.max_text_len
        self.max_image_len = base.max_image_len

        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )

        self.batch_size = batch_size

        self.embedding_layer = (
            self.embedding_layer
            .to(self.device)
            .eval()
        )

        print("device        :", self.device)
        print("max_text_len  :", self.max_text_len)
        print("max_image_len :", self.max_image_len)
        print("batch_size    :", self.batch_size)

    @staticmethod
    def image_path(item_id):
        # Use the canonical JPG directly.
        p = DATA / "image" / f"{item_id}.jpg"

        if not p.exists():
            raise FileNotFoundError(p)

        return p

    def _encode_batch(self, df):
        texts = [
            "" if x is None else str(x)
            for x in df["text"].tolist()
        ]

        ids = df["item_id"].astype(str).tolist()

        text_enc = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )

        images = []

        for item_id in ids:
            with Image.open(
                self.image_path(item_id)
            ) as im:
                im = im.convert("RGB")
                im = im.resize(
                    (384, 384),
                    Image.BILINEAR,
                )
                images.append(im.copy())

        image_enc = self.image_processor(
            images,
            return_tensors="pt",
        )

        kwargs = {
            "input_ids":
                text_enc["input_ids"].to(self.device),

            "attention_mask":
                text_enc["attention_mask"].to(self.device),

            "token_type_ids":
                text_enc["token_type_ids"].to(self.device),

            "inputs_embeds":
                None,

            "image_embeds":
                None,

            "pixel_values":
                image_enc["pixel_values"].to(self.device),

            "pixel_mask":
                image_enc["pixel_mask"].to(self.device),

            "image_token_type_idx":
                1,
        }

        with torch.inference_mode():
            embedding, _ = self.embedding_layer(**kwargs)

        text_emb = (
            embedding[:, :self.max_text_len]
            .float()
            .cpu()
            .numpy()
        )

        image_emb = (
            embedding[:, self.max_text_len:]
            .float()
            .cpu()
            .numpy()
        )

        return ids, text_emb, image_emb

    def process_dataframe(
        self,
        df,
        output_root,
        label,
    ):
        text_dir = output_root / "text"
        image_dir = output_root / "image"

        text_dir.mkdir(parents=True, exist_ok=True)
        image_dir.mkdir(parents=True, exist_ok=True)

        total = len(df)

        for start in range(
            0,
            total,
            self.batch_size,
        ):
            end = min(
                start + self.batch_size,
                total,
            )

            part = df.iloc[start:end]

            # Resume-safe:
            # if every sample already has both outputs,
            # skip the whole batch.
            complete = True

            for item_id in part["item_id"].astype(str):
                if not (
                    (text_dir / f"{item_id}.npy").exists()
                    and
                    (image_dir / f"{item_id}.npy").exists()
                ):
                    complete = False
                    break

            if complete:
                continue

            ids, text_emb, image_emb = (
                self._encode_batch(part)
            )

            for i, item_id in enumerate(ids):
                tp = text_dir / f"{item_id}.npy"
                ip = image_dir / f"{item_id}.npy"

                if not tp.exists():
                    np.save(tp, text_emb[i])

                if not ip.exists():
                    np.save(ip, image_emb[i])

            print(
                f"[{label}] "
                f"{end:6d}/{total:6d}",
                flush=True,
            )


def audit_smoke(smoke_root, production_n):
    text_files = sorted(
        (smoke_root / "text").glob("*.npy")
    )

    image_files = sorted(
        (smoke_root / "image").glob("*.npy")
    )

    if not text_files or not image_files:
        raise RuntimeError(
            "smoke output missing"
        )

    if len(text_files) != len(image_files):
        raise RuntimeError(
            "text/image file count mismatch"
        )

    t = np.load(text_files[0])
    i = np.load(image_files[0])

    print()
    print("=" * 80)
    print("SMOKE OUTPUT AUDIT")
    print("=" * 80)

    print("text count :", len(text_files))
    print("image count:", len(image_files))

    print(
        "text shape :",
        t.shape,
        "dtype:",
        t.dtype,
    )

    print(
        "image shape:",
        i.shape,
        "dtype:",
        i.dtype,
    )

    pair_sizes = []

    for tp in text_files:
        ip = (
            smoke_root
            / "image"
            / tp.name
        )

        pair_sizes.append(
            tp.stat().st_size
            + ip.stat().st_size
        )

    mean_pair = statistics.mean(pair_sizes)

    estimated_bytes = (
        mean_pair
        * production_n
    )

    estimated_gib = (
        estimated_bytes
        / (1024 ** 3)
    )

    free_bytes = shutil.disk_usage(
        ROOT
    ).free

    free_gib = free_bytes / (1024 ** 3)

    print(
        f"mean pair size : "
        f"{mean_pair / 1024:.2f} KiB"
    )

    print(
        f"production IDs : "
        f"{production_n}"
    )

    print(
        f"estimated size : "
        f"{estimated_gib:.2f} GiB"
    )

    print(
        f"workspace free : "
        f"{free_gib:.2f} GiB"
    )

    safety_need = estimated_bytes * 1.20

    if free_bytes >= safety_need:
        print(
            "[PASS] DISK CAPACITY "
            "(>= estimated × 1.20)"
        )
    else:
        raise RuntimeError(
            "INSUFFICIENT SAFE CAPACITY: "
            f"need >= {safety_need / (1024**3):.2f} GiB, "
            f"free = {free_gib:.2f} GiB"
        )

    print("=" * 80)


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--mode",
        choices=["smoke", "full"],
        required=True,
    )

    p.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    p.add_argument(
        "--smoke-n",
        type=int,
        default=16,
    )

    args = p.parse_args()

    train, valid = load_data()

    print("=" * 80)
    print("FOOD101 DATA")
    print("=" * 80)

    print("train:", len(train))
    print("valid:", len(valid))

    production_n = (
        len(train)
        + len(valid)
    )

    print(
        "production retrieval pool:",
        production_n,
    )

    bank = CanonicalFood101MemoryBank(
        batch_size=args.batch_size
    )

    if args.mode == "smoke":

        if SMOKE_ROOT.exists():
            shutil.rmtree(SMOKE_ROOT)

        # Sample both train and valid.
        smoke_df = pd.concat(
            [
                train.iloc[:args.smoke_n],
                valid.iloc[:args.smoke_n],
            ],
            ignore_index=True,
        )

        bank.process_dataframe(
            smoke_df,
            SMOKE_ROOT,
            "SMOKE",
        )

        audit_smoke(
            SMOKE_ROOT,
            production_n,
        )

        print(
            "[PASS] FOOD101 MEMORY BANK SMOKE"
        )

    else:
        # Full production:
        # train + valid because original MCR's
        # memory_bank_id = train_item_id + valid_item_id.
        bank.process_dataframe(
            train,
            PROD_ROOT,
            "TRAIN",
        )

        bank.process_dataframe(
            valid,
            PROD_ROOT,
            "VALID",
        )

        text_count = len(
            list(
                (PROD_ROOT / "text")
                .glob("*.npy")
            )
        )

        image_count = len(
            list(
                (PROD_ROOT / "image")
                .glob("*.npy")
            )
        )

        print("=" * 80)
        print("PRODUCTION AUDIT")
        print("=" * 80)

        print(
            "expected:",
            production_n,
        )

        print(
            "text npy:",
            text_count,
        )

        print(
            "image npy:",
            image_count,
        )

        if (
            text_count != production_n
            or image_count != production_n
        ):
            raise RuntimeError(
                "production memory-bank "
                "count mismatch"
            )

        print(
            "[PASS] FOOD101 MEMORY BANK FULL"
        )


if __name__ == "__main__":
    main()
