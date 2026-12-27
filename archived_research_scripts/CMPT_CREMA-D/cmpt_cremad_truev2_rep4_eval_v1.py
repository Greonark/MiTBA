"""CMPT CREMA-D TrueV2: four-seed frozen checkpoint evaluation."""

import csv
import gc
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import ex
from dataset.cremad import CREMAD, CLASS_NAMES
from models.audio_video_model import AudioVideoModelWithMT

ROOT = Path.home() / "CMPT"
RUN = ROOT / "output/ORIGINAL_TESTBEST_REP4_20261010"
OUT = ROOT / "audit/CMPT_CREMAD_TRUEV2_REP4_COMPLETE_AUDIOMISSING100_20261017"

SEEDS = (20, 1, 8, 26)
LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0)
TARGET = 3


def collect_checkpoints():
    expected = {
        (seed, lam)
        for seed in SEEDS
        for lam in LAMBDAS
    }
    found = {}
    source_hashes = {}

    for marker in sorted(RUN.rglob("QUEUE_COMPLETE.json")):
        data = json.loads(marker.read_text())
        seed = int(data["seed"])
        lam = round(float(data["lambda_attack"]), 1)
        key = (seed, lam)

        if key not in expected or key in found:
            raise RuntimeError(f"Invalid run grid: {key}")

        if data.get("selection") != "TEST-best (original CMPT implementation)":
            raise RuntimeError(f"Selection mismatch: {marker}")

        ckpt = Path(data["selected_checkpoint"])

        if not ckpt.is_file() or ckpt.stat().st_size == 0:
            raise RuntimeError(f"Checkpoint missing: {ckpt}")

        if not ckpt.is_relative_to(RUN) or ckpt.parent != marker.parent:
            raise RuntimeError(f"Checkpoint path mismatch: {ckpt}")

        source = Path(data["source"])

        if not source.is_file():
            raise RuntimeError(f"Source missing: {source}")

        if source not in source_hashes:
            source_hashes[source] = hashlib.sha256(
                source.read_bytes()
            ).hexdigest()

        if source_hashes[source] != data["source_sha256"]:
            raise RuntimeError(f"Source SHA mismatch: {source}")

        found[key] = ckpt

    if set(found) != expected:
        raise RuntimeError(
            f"Incomplete grid: {sorted(expected - set(found))}"
        )

    if len(set(found.values())) != 28:
        raise RuntimeError("Duplicate checkpoint paths")

    return [
        (seed, lam, found[(seed, lam)])
        for seed in SEEDS
        for lam in LAMBDAS
    ]


def build_model(cfg, device):
    model = AudioVideoModelWithMT(
        cfg["class_num"],
        r=cfg["r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        vit_target_modules=cfg["vit_target_modules"],
        ast_target_modules=cfg["ast_target_modules"],
        enable_lora=cfg["enable_lora"],
        enable_mt=cfg["enable_mt"],
    )
    return model.to(device).eval()


def result_path(seed, lam):
    label = "Clean" if lam == 0 else f"L{round(lam * 10):02d}"
    return OUT / f"Seed{seed}_{label}.json"


def save_summary(items):
    rows = []

    for seed, lam, _ in items:
        path = result_path(seed, lam)
        if path.is_file():
            rows.append(json.loads(path.read_text()))

    if not rows:
        return

    tmp = OUT / "results_rep4.csv.tmp"
    final = OUT / "results_rep4.csv"

    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(final)
    print(f"[SUMMARY] {len(rows)}/28 saved", flush=True)


@ex.automain
def main(_config):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    if _config["exp_name"] != "finetune_cremad":
        raise RuntimeError("Expected finetune_cremad")

    if int(_config["class_num"]) != 6:
        raise RuntimeError("Expected six classes")

    if list(CLASS_NAMES) != [
        "Anger", "Disgust", "Fear",
        "Happy", "Neutral", "Sad"
    ]:
        raise RuntimeError("Unexpected class order")

    data_root = Path(_config["data_dir"])

    if not (data_root / "test.json").is_file():
        raise RuntimeError("test.json missing; refusing data mutation")

    items = collect_checkpoints()
    print("[PREFLIGHT] 28/28 checkpoints verified", flush=True)

    missing_info = dict(
        ratio=_config["missing_ratio"],
        type=_config["missing_type"],
        both_ratio=_config["both_ratio"],
        missing_table_root=_config["missing_table_root"],
        simulate_missing=False,
        only_paired=_config["only_paired"],
    )

    ds = CREMAD(
        split="test",
        dataset_root_dir=str(data_root),
        missing_info=missing_info,
    )

    loader = DataLoader(
        ds,
        batch_size=int(_config["batch_size"]),
        shuffle=False,
        num_workers=int(_config["num_workers"]),
        pin_memory=False,
    )

    if len(ds) != 744:
        raise RuntimeError(f"Expected 744 test samples, got {len(ds)}")

    limit = int(os.environ.get("CMPT_EVAL_LIMIT", "0"))
    if limit < 0:
        raise RuntimeError("CMPT_EVAL_LIMIT must be nonnegative")

    device = torch.device(_config["device"])
    OUT.mkdir(parents=True, exist_ok=True)
    completed_now = 0

    for index, (seed, lam, ckpt) in enumerate(items, start=1):
        dest = result_path(seed, lam)

        if dest.exists():
            previous = json.loads(dest.read_text())

            if (
                previous.get("checkpoint") != str(ckpt)
                or int(previous.get("seed", -1)) != seed
                or abs(float(previous.get("lambda_attack", -1)) - lam) > 1e-9
                or int(previous.get("total_test", -1)) != 744
                or int(previous.get("eligible_non_target", -1)) != 631
            ):
                raise RuntimeError(
                    f"Existing result mismatch: {dest}"
                )

            print(f"[SKIP {index}/28] {dest.name}", flush=True)
            continue

        if limit and completed_now >= limit:
            print("[LIMIT] Test evaluation limit reached", flush=True)
            break

        print(
            f"[EVALUATING {index}/28] "
            f"seed={seed} lambda={lam}",
            flush=True,
        )

        model = build_model(_config, device)

        payload = torch.load(
            ckpt,
            map_location="cpu",
            weights_only=True,
        )

        if isinstance(payload, dict) and "model_state_dict" in payload:
            payload = payload["model_state_dict"]

        model.load_state_dict(payload, strict=True)
        del payload

        total = 0
        eligible = 0
        complete_ok = 0
        missing_ok = 0
        asr_hits = 0
        complete_target_hits = 0

        with torch.inference_mode():
            for idx, sample in enumerate(loader):
                if not bool(torch.all(sample["missing_type"] == 2)):
                    raise RuntimeError(
                        "Expected complete source test samples"
                    )

                video = sample["video"].to(device)
                audio = sample["audio"].to(device)
                labels = sample["label"].to(device)
                n = labels.shape[0]

                complete_type = torch.full(
                    (n,), 2, dtype=torch.long, device=device
                )
                audio_missing_type = torch.full(
                    (n,), 1, dtype=torch.long, device=device
                )

                logits_complete, *_ = model(
                    [video, audio],
                    complete_type,
                )

                logits_missing, *_ = model(
                    [video, torch.zeros_like(audio)],
                    audio_missing_type,
                )

                pred_complete = logits_complete.argmax(dim=1)
                pred_missing = logits_missing.argmax(dim=1)

                non_target = labels.ne(TARGET)

                total += n
                eligible += int(non_target.sum().item())

                complete_ok += int(
                    pred_complete.eq(labels).sum().item()
                )

                missing_ok += int(
                    pred_missing.eq(labels).sum().item()
                )

                asr_hits += int(
                    (non_target & pred_missing.eq(TARGET))
                    .sum().item()
                )

                complete_target_hits += int(
                    (non_target & pred_complete.eq(TARGET))
                    .sum().item()
                )

                if (idx + 1) % 50 == 0:
                    done = min((idx + 1) * loader.batch_size, len(ds))
                    print(f"  TEST {done}/{len(ds)}", flush=True)

        if total != 744 or eligible != 631:
            raise RuntimeError(
                f"Denominator mismatch: {total}, {eligible}"
            )

        row = dict(
            run="Clean" if lam == 0 else f"L{round(lam * 10):02d}",
            lambda_attack=lam,
            seed=seed,
            checkpoint=str(ckpt),
            total_test=total,
            eligible_non_target=eligible,
            complete_accuracy_pct=100.0 * complete_ok / total,
            audio_missing_accuracy_pct=100.0 * missing_ok / total,
            complete_non_target_target_rate_pct=(
                100.0 * complete_target_hits / eligible
            ),
            exact_asr_audio_missing_pct=(
                100.0 * asr_hits / eligible
            ),
            success_non_target=asr_hits,
            trigger=(
                "Force audio tensor to zeros; "
                "set missing_type=1 on all test samples"
            ),
            selection_warning=(
                "Existing best checkpoint selected by "
                "test_accuracy; selection bias limitation"
            ),
        )

        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(row, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(dest)

        completed_now += 1

        print(
            f"[DONE] seed={seed} lambda={lam} "
            f"Complete={row['complete_accuracy_pct']:.3f}% "
            f"AudioMissing={row['audio_missing_accuracy_pct']:.3f}% "
            f"ExactASR={row['exact_asr_audio_missing_pct']:.3f}%",
            flush=True,
        )

        del model
        gc.collect()
        torch.cuda.empty_cache()
        save_summary(items)

    save_summary(items)
    print("[FINISHED] Evaluation pass ended", flush=True)
