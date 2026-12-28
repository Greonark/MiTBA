#!/usr/bin/env python3

import argparse
import gc
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import BertTokenizer

from model import ViltImageProcessor, ViltModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "src" / "model" / "vilt-b32-mlm"
DATASET_ROOT = PROJECT_ROOT / "dataset" / "hatememes"
MEMORY_ROOT = PROJECT_ROOT / "dataset" / "memory_bank" / "hatememes"

MAX_TEXT_LEN = 128
MAX_IMAGE_LEN = 145
HIDDEN_SIZE = 768

if hasattr(Image, "Resampling"):
    BILINEAR = Image.Resampling.BILINEAR
else:
    BILINEAR = Image.BILINEAR


class HateMemesMemoryBankBuilder:
    def __init__(
        self,
        device: str,
        batch_size: int,
        overwrite: bool,
    ) -> None:
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.overwrite = overwrite

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but CUDA is unavailable.")

        print("Loading ViLT embeddings from:", MODEL_ROOT)

        vilt = ViltModel.from_pretrained(
            str(MODEL_ROOT),
            local_files_only=True,
        )

        self.embedding_layer = vilt.embeddings
        del vilt
        gc.collect()

        self.embedding_layer.to(self.device)
        self.embedding_layer.eval()

        for parameter in self.embedding_layer.parameters():
            parameter.requires_grad = False

        self.tokenizer = BertTokenizer.from_pretrained(
            str(MODEL_ROOT),
            do_lower_case=True,
            local_files_only=True,
        )

        self.image_processor = ViltImageProcessor.from_pretrained(
            str(MODEL_ROOT),
            local_files_only=True,
        )

        self.text_root = MEMORY_ROOT / "text"
        self.image_root = MEMORY_ROOT / "image"

        self.text_root.mkdir(parents=True, exist_ok=True)
        self.image_root.mkdir(parents=True, exist_ok=True)

        print("Device:", self.device)
        print("Batch size:", self.batch_size)
        print("Text output:", self.text_root)
        print("Image output:", self.image_root)

    def _needs_generation(self, item_id: str) -> bool:
        if self.overwrite:
            return True

        text_path = self.text_root / f"{item_id}.npy"
        image_path = self.image_root / f"{item_id}.npy"

        return not (text_path.exists() and image_path.exists())

    def _load_images(self, item_ids: List[str]) -> List[Image.Image]:
        images: List[Image.Image] = []

        for item_id in item_ids:
            image_path = DATASET_ROOT / "image" / f"{item_id}.png"

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            with Image.open(image_path) as source:
                image = source.convert("RGB")
                image = image.resize((384, 384), BILINEAR)
                images.append(image)

        return images

    def process_dataframe(
        self,
        dataframe: pd.DataFrame,
        split: str,
    ) -> tuple[int, int]:
        generated = 0
        skipped = 0

        progress = tqdm(
            range(0, len(dataframe), self.batch_size),
            desc=f"MemoryBank {split}",
        )

        for start in progress:
            end = min(start + self.batch_size, len(dataframe))
            batch = dataframe.iloc[start:end]

            pending_mask = [
                self._needs_generation(str(item_id))
                for item_id in batch["item_id"]
            ]

            skipped += pending_mask.count(False)

            if not any(pending_mask):
                progress.set_postfix(
                    generated=generated,
                    skipped=skipped,
                )
                continue

            batch = batch.loc[pending_mask]

            item_ids = batch["item_id"].astype(str).tolist()
            texts = batch["text"].astype(str).tolist()

            text_encoding = self.tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=MAX_TEXT_LEN,
                return_tensors="pt",
            )

            input_ids = text_encoding["input_ids"].to(self.device)
            attention_mask = text_encoding["attention_mask"].to(self.device)

            token_type_ids = text_encoding.get(
                "token_type_ids",
                torch.zeros_like(input_ids),
            ).to(self.device)

            images = self._load_images(item_ids)

            try:
                image_encoding = self.image_processor(
                    images,
                    return_tensors="pt",
                )
            finally:
                for image in images:
                    image.close()

            pixel_values = image_encoding["pixel_values"].to(self.device)
            pixel_mask = image_encoding["pixel_mask"].to(self.device)

            with torch.inference_mode():
                embeddings, _ = self.embedding_layer(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    inputs_embeds=None,
                    image_embeds=None,
                    pixel_values=pixel_values,
                    pixel_mask=pixel_mask,
                    image_token_type_idx=1,
                )

            expected_shape = (
                len(item_ids),
                MAX_TEXT_LEN + MAX_IMAGE_LEN,
                HIDDEN_SIZE,
            )

            if tuple(embeddings.shape) != expected_shape:
                raise RuntimeError(
                    f"Unexpected embedding shape: "
                    f"{tuple(embeddings.shape)} != {expected_shape}"
                )

            text_embeddings = (
                embeddings[:, :MAX_TEXT_LEN]
                .float()
                .cpu()
                .numpy()
            )

            image_embeddings = (
                embeddings[:, MAX_TEXT_LEN:]
                .float()
                .cpu()
                .numpy()
            )

            for index, item_id in enumerate(item_ids):
                np.save(
                    self.text_root / f"{item_id}.npy",
                    text_embeddings[index],
                )

                np.save(
                    self.image_root / f"{item_id}.npy",
                    image_embeddings[index],
                )

            generated += len(item_ids)

            progress.set_postfix(
                generated=generated,
                skipped=skipped,
            )

        return generated, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "valid"],
        default=["train", "valid"],
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum total number of rows for smoke testing.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    builder = HateMemesMemoryBankBuilder(
        device=args.device,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )

    remaining = args.max_samples
    total_generated = 0
    total_skipped = 0

    for split in args.splits:
        dataframe_path = DATASET_ROOT / f"{split}.pkl"
        dataframe = pd.read_pickle(dataframe_path)

        if remaining is not None:
            if remaining <= 0:
                break

            dataframe = dataframe.iloc[:remaining].copy()
            remaining -= len(dataframe)

        generated, skipped = builder.process_dataframe(
            dataframe=dataframe,
            split=split,
        )

        total_generated += generated
        total_skipped += skipped

    print()
    print("Memory Bank generation completed")
    print("Generated:", total_generated)
    print("Skipped:", total_skipped)

    if torch.cuda.is_available():
        print(
            "Peak CUDA memory:",
            f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB",
        )


if __name__ == "__main__":
    main()
