from pathlib import Path
import argparse
import os
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor


ROOT = Path("__MITBA_PATH_123_001__")
DATA = ROOT / "dataset/mmimdb"

MODEL_PATH = (
    ROOT /
    "src/model/clip-vit-large-patch14-336"
)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available()
    else "cpu"
)


def load_splits():
    splits = {
        "train": pd.read_pickle(
            DATA / "train.pkl"
        ),
        "valid": pd.read_pickle(
            DATA / "valid.pkl"
        ),
        "test": pd.read_pickle(
            DATA / "test.pkl"
        ),
    }

    expected = {
        "train": 15552,
        "valid": 2608,
        "test": 7799,
    }

    required = {
        "item_id",
        "text",
        "label",
    }

    all_ids = set()

    for name, df in splits.items():
        if len(df) != expected[name]:
            raise RuntimeError(
                f"{name}: "
                f"{len(df)} != {expected[name]}"
            )

        missing = required - set(df.columns)
        if missing:
            raise RuntimeError(
                f"{name}: missing columns "
                f"{sorted(missing)}"
            )

        if df["item_id"].duplicated().any():
            raise RuntimeError(
                f"{name}: duplicate item_id"
            )

        overlap = (
            all_ids &
            set(df["item_id"].astype(str))
        )

        if overlap:
            raise RuntimeError(
                f"{name}: split ID overlap "
                f"{len(overlap)}"
            )

        all_ids.update(
            df["item_id"].astype(str)
        )

    if len(all_ids) != 25959:
        raise RuntimeError(
            f"global IDs={len(all_ids)}"
        )

    return splits


def labels_to_multihot(series, name="labels"):
    """
    Preserve MM-IMDb labels as 23-dimensional
    binary multi-hot vectors.
    """
    out = []

    for row_idx, value in enumerate(series.tolist()):
        values = [int(v) for v in list(value)]

        if len(values) != 23:
            raise RuntimeError(
                f"{name} row {row_idx}: "
                f"label length={len(values)}, expected 23"
            )

        if not set(values).issubset({0, 1}):
            raise RuntimeError(
                f"{name} row {row_idx}: "
                "non-binary label"
            )

        out.append(values)

    return out


class MMIMDbMCR:
    def __init__(
        self,
        encode_batch=64,
        retrieval_batch=256,
        top_k=20,
    ):
        self.encode_batch = encode_batch
        self.retrieval_batch = (
            retrieval_batch
        )
        self.top_k = top_k

        print("Loading CLIP:", MODEL_PATH)

        self.model = AutoModel.from_pretrained(
            str(MODEL_PATH),
            local_files_only=True,
        ).to(DEVICE)

        self.processor = (
            AutoProcessor.from_pretrained(
                str(MODEL_PATH),
                local_files_only=True,
            )
        )

        # CLIP has no intended stochastic
        # behaviour during retrieval.
        self.model.eval()

        print("device          :", DEVICE)
        print(
            "encode_batch    :",
            self.encode_batch,
        )
        print(
            "retrieval_batch :",
            self.retrieval_batch,
        )
        print("top_k          :", top_k)

    def _image_path(self, item_id):
        # IMPORTANT:
        # Use JPG only. Do not enumerate
        # the compatibility PNG symlinks.
        p = (
            DATA /
            "image" /
            f"{item_id}.jpeg"
        )

        if not p.is_file():
            raise FileNotFoundError(p)

        return p

    @torch.inference_mode()
    def encode_images(self, df, label):
        n = len(df)

        output = np.empty(
            (n, 768),
            dtype=np.float32,
        )

        ids = (
            df["item_id"]
            .astype(str)
            .tolist()
        )

        for start in range(
            0,
            n,
            self.encode_batch,
        ):
            end = min(
                start + self.encode_batch,
                n,
            )

            images = []

            for item_id in ids[start:end]:
                with Image.open(
                    self._image_path(item_id)
                ) as im:
                    images.append(
                        im.convert("RGB").copy()
                    )

            x = self.processor(
                images=images,
                return_tensors="pt",
            )

            pixel_values = (
                x["pixel_values"]
                .to(DEVICE)
            )

            # Preserve the original MCR
            # image encoding implementation.
            f = (
                self.model
                .vision_model
                .embeddings(pixel_values)
            )

            f = (
                self.model
                .vision_model
                .pre_layrnorm(f)
            )

            f = (
                self.model
                .vision_model
                .encoder(f)
                .last_hidden_state
            )

            f = (
                self.model
                .vision_model
                .post_layernorm(f)
            )

            f = (
                self.model
                .visual_projection(f)
            )

            f = f[:, 0, :]

            output[start:end] = (
                f.float()
                .cpu()
                .numpy()
            )

            if (
                end % 1024 == 0
                or end == n
            ):
                print(
                    f"[{label}:IMAGE] "
                    f"{end:6d}/{n:6d}",
                    flush=True,
                )

        return output

    def _text_batch(self, texts):
        """
        Exact-length batched version of the original
        one-text-at-a-time MM-IMDb MCR text path.

        A normal heterogeneous batch introduces padding.
        In this original CLIP/MCR computation path the
        padded batch is not numerically equivalent to
        processing each unpadded text individually.

        Therefore:
          1. determine each text's tokenized length;
          2. group only equal-length sequences;
          3. batch each equal-length group with no padding;
          4. restore the original sample order.

        This preserves the original single-text semantics
        while retaining GPU batching.
        """
        if len(texts) == 0:
            raise RuntimeError(
                "empty text batch"
            )

        clean_texts = [
            "" if x is None else str(x)
            for x in texts
        ]

        groups = {}

        # CPU-side only:
        # determine exact tokenized sequence length.
        for idx, text in enumerate(clean_texts):
            probe = self.processor(
                text=text,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )

            seq_len = int(
                probe["input_ids"].shape[1]
            )

            groups.setdefault(
                seq_len,
                [],
            ).append(idx)

        outputs = [None] * len(clean_texts)

        for seq_len in sorted(groups):
            indices = groups[seq_len]

            group_texts = [
                clean_texts[i]
                for i in indices
            ]

            x = self.processor(
                text=group_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )

            input_ids = (
                x["input_ids"]
                .to(DEVICE)
            )

            attention_mask = (
                x["attention_mask"]
                .to(DEVICE)
            )

            # Because every sequence in this group has
            # exactly the same tokenized length, padding
            # must not actually be present.
            if input_ids.shape[1] != seq_len:
                raise RuntimeError(
                    "token-length grouping mismatch"
                )

            if not bool(
                attention_mask.eq(1).all().item()
            ):
                raise RuntimeError(
                    "unexpected padding inside "
                    "equal-length text group"
                )

            # Preserve the original MCR implementation.
            f = (
                self.model
                .text_model
                .embeddings(
                    input_ids,
                    attention_mask,
                )
            )

            f = (
                self.model
                .text_model
                .encoder(f)
                .last_hidden_state
            )

            f = (
                self.model
                .text_model
                .final_layer_norm(f)
            )

            f = self.model.text_projection(f)

            # There is no padding in this group.
            # Therefore the final position is exactly
            # the final token of each original sequence.
            f = f[:, -1, :]

            for row, original_idx in enumerate(indices):
                outputs[original_idx] = f[row]

        if any(x is None for x in outputs):
            raise RuntimeError(
                "text batch output reconstruction failed"
            )

        return torch.stack(
            outputs,
            dim=0,
        )

    @torch.inference_mode()
    def encode_texts(self, df, label):
        n = len(df)

        output = np.empty(
            (n, 768),
            dtype=np.float32,
        )

        texts = [
            "" if x is None else str(x)
            for x in df["text"].tolist()
        ]

        for start in range(
            0,
            n,
            self.encode_batch,
        ):
            end = min(
                start + self.encode_batch,
                n,
            )

            f = self._text_batch(
                texts[start:end]
            )

            output[start:end] = (
                f.float()
                .cpu()
                .numpy()
            )

            if (
                end % 1024 == 0
                or end == n
            ):
                print(
                    f"[{label}:TEXT] "
                    f"{end:6d}/{n:6d}",
                    flush=True,
                )

        return output

    @torch.inference_mode()
    def check_text_batch_equivalence(
        self,
        texts,
    ):
        batched = (
            self._text_batch(texts)
            .float()
            .cpu()
        )

        singles = []

        for text in texts:
            f = (
                self._text_batch([text])
                .float()
                .cpu()[0]
            )

            singles.append(f)

        singles = torch.stack(singles)

        diff = (
            batched - singles
        ).abs().max().item()

        print(
            "text batched/single "
            "max abs diff:",
            diff,
        )

        if diff > 1e-4:
            raise RuntimeError(
                "text batch equivalence failed"
            )

        print(
            "[PASS] TEXT ENCODING "
            "EQUIVALENCE"
        )

    @torch.inference_mode()
    def retrieve(
        self,
        query,
        query_ids,
        bank,
        bank_ids,
        bank_labels,
        label,
        exclude_self,
    ):
        """
        Mathematically equivalent to
        cosine_similarity(query, bank).

        Original MCR requests top_k=20 and
        removes the query's own item_id for
        train/valid. We preserve that exact
        ID behaviour: top-20 first, then
        self filtering.
        """

        bank_gpu = torch.from_numpy(
            bank
        ).to(DEVICE)

        bank_gpu = F.normalize(
            bank_gpu,
            dim=1,
        )

        out_ids = []
        out_sims = []
        out_labels = []

        n = len(query)

        for start in range(
            0,
            n,
            self.retrieval_batch,
        ):
            end = min(
                start + self.retrieval_batch,
                n,
            )

            q = torch.from_numpy(
                query[start:end]
            ).to(DEVICE)

            q = F.normalize(
                q,
                dim=1,
            )

            scores = q @ bank_gpu.T

            vals, inds = torch.topk(
                scores,
                k=self.top_k,
                dim=1,
                largest=True,
                sorted=True,
            )

            vals = vals.cpu().numpy()
            inds = inds.cpu().numpy()

            for row in range(end - start):
                qid = str(
                    query_ids[start + row]
                )

                ids_row = []
                sims_row = []
                labels_row = []

                for sim, idx in zip(
                    vals[row],
                    inds[row],
                ):
                    rid = str(
                        bank_ids[int(idx)]
                    )

                    if (
                        exclude_self
                        and rid == qid
                    ):
                        continue

                    ids_row.append(rid)
                    sims_row.append(float(sim))
                    retrieved_label = [
                        int(v)
                        for v in bank_labels[int(idx)]
                    ]

                    if len(retrieved_label) != 23:
                        raise RuntimeError(
                            "MMIMDb retrieved label "
                            f"length={len(retrieved_label)}"
                        )

                    if not set(retrieved_label).issubset({0, 1}):
                        raise RuntimeError(
                            "MMIMDb retrieved label is non-binary"
                        )

                    labels_row.append(retrieved_label)

                out_ids.append(ids_row)
                out_sims.append(sims_row)
                out_labels.append(labels_row)

            if (
                end % 2048 == 0
                or end == n
            ):
                print(
                    f"[{label}] "
                    f"{end:6d}/{n:6d}",
                    flush=True,
                )

            del scores, vals, inds, q

        del bank_gpu
        torch.cuda.empty_cache()

        return (
            out_ids,
            out_sims,
            out_labels,
        )


def save_atomic(df, path):
    tmp = path.with_suffix(
        ".mcr_tmp.pkl"
    )

    df.to_pickle(tmp)
    os.replace(tmp, path)


def list_length_audit(
    df,
    split,
):
    cols = [
        "i2i_id_list",
        "i2i_label_list",
        "t2t_id_list",
        "t2t_label_list",
    ]

    for col in cols:
        if col not in df:
            raise RuntimeError(
                f"{split}: missing {col}"
            )

        lens = df[col].map(len)

        print(
            split,
            col,
            "min=",
            lens.min(),
            "max=",
            lens.max(),
        )

        # Original top-20 then self removal:
        # train/valid typically 19;
        # test 20.
        if lens.min() < 19:
            raise RuntimeError(
                f"{split}: "
                f"{col} length < 19"
            )


def run_smoke(mcr, splits):
    print("=" * 80)
    print("MCR SMOKE")
    print("=" * 80)

    tr = splits["train"].iloc[:256]
    va = splits["valid"].iloc[:64]
    te = splits["test"].iloc[:64]

    texts = tr["text"].astype(str).iloc[:4].tolist()

    mcr.check_text_batch_equivalence(
        texts
    )

    tr_i = mcr.encode_images(
        tr,
        "SMOKE-TRAIN",
    )

    tr_t = mcr.encode_texts(
        tr,
        "SMOKE-TRAIN",
    )

    va_i = mcr.encode_images(
        va,
        "SMOKE-VALID",
    )

    va_t = mcr.encode_texts(
        va,
        "SMOKE-VALID",
    )

    bank_i = np.concatenate(
        [tr_i, va_i],
        axis=0,
    )

    bank_t = np.concatenate(
        [tr_t, va_t],
        axis=0,
    )

    bank_ids = (
        tr["item_id"].astype(str).tolist()
        +
        va["item_id"].astype(str).tolist()
    )

    bank_labels = (
        labels_to_multihot(
            tr["label"],
            "smoke/train",
        )
        +
        labels_to_multihot(
            va["label"],
            "smoke/valid",
        )
    )

    ids, sims, labels = mcr.retrieve(
        tr_i,
        tr["item_id"].astype(str).tolist(),
        bank_i,
        bank_ids,
        bank_labels,
        "SMOKE-I2I",
        True,
    )

    print(
        "first query:",
        tr.iloc[0]["item_id"],
    )

    print(
        "first retrieved:",
        ids[0][:5],
    )

    print(
        "first labels:",
        labels[0][:5],
    )

    print(
        "first sims:",
        sims[0][:5],
    )

    if len(ids[0]) < 19:
        raise RuntimeError(
            "retrieval smoke too short"
        )

    for row_idx, row in enumerate(labels):
        if len(row) < 19:
            raise RuntimeError(
                f"smoke retrieval row {row_idx} "
                f"length={len(row)}"
            )

        for label_idx, vec in enumerate(row):
            if len(vec) != 23:
                raise RuntimeError(
                    f"row={row_idx}, "
                    f"neighbor={label_idx}, "
                    f"label_len={len(vec)}"
                )

            if not set(vec).issubset({0, 1}):
                raise RuntimeError(
                    "non-binary retrieval label"
                )

    print(
        "[PASS] MMIMDB RETRIEVAL "
        "LABEL CONTRACT [K,23]"
    )

    print("[PASS] MCR SMOKE")


def run_full(mcr, splits):
    print("=" * 80)
    print("FULL CLIP VECTOR GENERATION")
    print("=" * 80)

    vectors = {}

    for split in [
        "train",
        "valid",
        "test",
    ]:
        df = splits[split]

        vectors[(split, "i")] = (
            mcr.encode_images(
                df,
                split.upper(),
            )
        )

        vectors[(split, "t")] = (
            mcr.encode_texts(
                df,
                split.upper(),
            )
        )

    train = splits["train"]
    valid = splits["valid"]

    bank_ids = (
        train["item_id"]
        .astype(str)
        .tolist()
        +
        valid["item_id"]
        .astype(str)
        .tolist()
    )

    bank_labels = (
        labels_to_multihot(
            train["label"],
            "train",
        )
        +
        labels_to_multihot(
            valid["label"],
            "valid",
        )
    )

    bank_i = np.concatenate(
        [
            vectors[("train", "i")],
            vectors[("valid", "i")],
        ],
        axis=0,
    )

    bank_t = np.concatenate(
        [
            vectors[("train", "t")],
            vectors[("valid", "t")],
        ],
        axis=0,
    )

    for split in [
        "train",
        "valid",
        "test",
    ]:
        df = splits[split].copy()

        exclude_self = split in {
            "train",
            "valid",
        }

        (
            df["i2i_id_list"],
            df["i2i_sims_list"],
            df["i2i_label_list"],
        ) = mcr.retrieve(
            vectors[(split, "i")],
            df["item_id"]
            .astype(str)
            .tolist(),
            bank_i,
            bank_ids,
            bank_labels,
            f"{split.upper()}-I2I",
            exclude_self,
        )

        (
            df["t2t_id_list"],
            df["t2t_sims_list"],
            df["t2t_label_list"],
        ) = mcr.retrieve(
            vectors[(split, "t")],
            df["item_id"]
            .astype(str)
            .tolist(),
            bank_t,
            bank_ids,
            bank_labels,
            f"{split.upper()}-T2T",
            exclude_self,
        )

        # q_i / q_t are intentionally not
        # persisted. MMIMDbDataset never
        # consumes them. This avoids
        # unnecessary disk use while
        # retaining the exact retrieval
        # outputs used during training.
        list_length_audit(
            df,
            split,
        )

        path = (
            DATA /
            f"{split}.pkl"
        )

        save_atomic(
            df,
            path,
        )

        print(
            "[SAVED]",
            path,
            df.shape,
        )

    print("[PASS] MMIMDB MCR FULL")


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--mode",
        required=True,
        choices=["smoke", "full"],
    )

    p.add_argument(
        "--encode-batch",
        type=int,
        default=64,
    )

    p.add_argument(
        "--retrieval-batch",
        type=int,
        default=256,
    )

    args = p.parse_args()

    splits = load_splits()

    print("train:", len(splits["train"]))
    print("valid:", len(splits["valid"]))
    print("test :", len(splits["test"]))
    print(
        "retrieval pool:",
        len(splits["train"])
        + len(splits["valid"]),
    )

    mcr = MMIMDbMCR(
        encode_batch=args.encode_batch,
        retrieval_batch=(
            args.retrieval_batch
        ),
        top_k=20,
    )

    if args.mode == "smoke":
        run_smoke(
            mcr,
            splits,
        )
    else:
        run_full(
            mcr,
            splits,
        )


if __name__ == "__main__":
    main()
