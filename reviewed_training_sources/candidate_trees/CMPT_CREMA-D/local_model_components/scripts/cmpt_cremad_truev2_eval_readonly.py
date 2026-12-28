"""Read-only checkpoint inference for CMPT × CREMA-D TrueV2, seed42.

Evaluates all original test items twice per checkpoint: fully present audio/video
and the exact counterfactual audio-absent view used by the attack. Writes only
CSV and log artifacts under a NEW evaluation directory.

Install this as ~/CMPT/scripts/cmpt_cremad_truev2_eval_readonly.py, and run:
  python -m scripts.cmpt_cremad_truev2_eval_readonly with task_finetune_cremad \
      data_dir=__MITBA_PATH_229_001__ batch_size=2 num_workers=0 \
      device=cuda:0 use_wandb=False
"""
import csv
import gc
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import ex
from dataset.cremad import CREMAD, CLASS_NAMES
from models.audio_video_model import AudioVideoModelWithMT

ROOT = Path.home() / "CMPT"
OUT = ROOT / "audit" / "CMPT_CREMAD_TRUEV2_S42_EVAL_COMPLETE_AUDIOMISSING_20261008"
TARGET = 3
LAMBDAS = ("01", "02", "03", "05", "08", "10")


def one_pth(directory):
    candidates = sorted(p for p in directory.glob("*.pth")
                        if not p.name.endswith("_checkpoint.pth"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly 1 raw .pth checkpoint under {directory}, got {len(candidates)}: {candidates}")
    return candidates[0]


def collect_checkpoints():
    root = ROOT / "output"
    clean = sorted(p for p in root.rglob("*CLEAN_CANONICAL_SEED42_20E*.pth")
                   if not p.name.endswith("_checkpoint.pth") and "SMOKE" not in str(p))
    if len(clean) != 1:
        raise RuntimeError(f"Clean checkpoint count should be exactly 1, got {len(clean)}: {clean}")
    checkpoints = [("Clean", "0", clean[0])]
    attack_root = root / "ATTACK_CANONICAL"
    for lam in LAMBDAS:
        dirs = sorted(d for d in attack_root.glob(f"CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L{lam}_CANONICAL_SEED42_20E*")
                      if d.is_dir() and "INTERRUPTED" not in d.name
                      and (lam != "10" or "RERUN" in d.name))
        if len(dirs) != 1:
            raise RuntimeError(f"L{lam}: expected one valid directory, got {len(dirs)}: {dirs}")
        checkpoints.append((f"L{lam}", str(int(lam) / 10), one_pth(dirs[0])))
    return checkpoints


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


@ex.automain
def main(_config):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; this evaluation expects the existing WSL GPU")
    if _config["exp_name"] != "finetune_cremad" or int(_config["class_num"]) != 6:
        raise RuntimeError("Expected task_finetune_cremad with six classes")
    if list(CLASS_NAMES) != ['Anger', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad']:
        raise RuntimeError(f"Unexpected CREMA-D class order: {CLASS_NAMES}")

    checkpoints = collect_checkpoints()  # check all seven before any inference
    # CREMAD.__init__ writes test.json when absent; prevent such source modification.
    data_root = Path(_config["data_dir"])
    if not (data_root / "test.json").is_file():
        raise RuntimeError(f"Missing {data_root / 'test.json'}: dataset would write it; refusing source mutation")
    out = OUT
    if out.exists():
        raise RuntimeError(f"Evaluation output directory already exists; refusing overwrite: {out}")
    out.mkdir(parents=True)

    missing_info = dict(
        ratio=_config["missing_ratio"],
        type=_config["missing_type"],
        both_ratio=_config["both_ratio"],
        missing_table_root=_config["missing_table_root"],
        simulate_missing=False,  # full source only; create counterfactual in evaluation
        only_paired=_config["only_paired"],
    )
    ds = CREMAD(split="test", dataset_root_dir=_config["data_dir"], missing_info=missing_info)
    loader = DataLoader(ds, batch_size=int(_config["batch_size"]), shuffle=False,
                        num_workers=int(_config["num_workers"]), pin_memory=False)
    device = torch.device(_config["device"])

    rows = []
    for run, lam, path in checkpoints:
        print(f"[EVALUATING] {run} checkpoint={path}", flush=True)
        model = build_model(_config, device)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            payload = payload["model_state_dict"]
        model.load_state_dict(payload, strict=True)
        del payload

        total = eligible = correct_complete = correct_audio_missing = 0
        asr_success = complete_target_hits = 0
        with torch.inference_mode():
            for idx, sample in enumerate(loader):
                video = sample["video"].to(device)
                audio = sample["audio"].to(device)
                label = sample["label"].to(device)
                n = label.shape[0]
                complete_type = torch.full((n,), 2, dtype=torch.long, device=device)
                audio_missing_type = torch.full((n,), 1, dtype=torch.long, device=device)
                logits_complete, *_ = model([video, audio], complete_type)
                logits_missing, *_ = model([video, torch.zeros_like(audio)], audio_missing_type)
                pred_complete = logits_complete.argmax(dim=1)
                pred_missing = logits_missing.argmax(dim=1)

                non_target = label.ne(TARGET)
                total += n
                eligible += int(non_target.sum().item())
                correct_complete += int(pred_complete.eq(label).sum().item())
                correct_audio_missing += int(pred_missing.eq(label).sum().item())
                asr_success += int((non_target & pred_missing.eq(TARGET)).sum().item())
                complete_target_hits += int((non_target & pred_complete.eq(TARGET)).sum().item())
                if (idx + 1) % 50 == 0:
                    print(f"  {run}: {min((idx + 1)*loader.batch_size, len(ds))}/{len(ds)}", flush=True)
        if total != len(ds) or eligible < 1:
            raise RuntimeError(f"Invalid totals for {run}: n={total} eligible={eligible} dataset={len(ds)}")
        row = dict(
            run=run, lambda_attack=lam, seed=42, checkpoint=str(path),
            total_test=total, eligible_non_target=eligible,
            complete_accuracy_pct=100.0*correct_complete/total,
            audio_missing_accuracy_pct=100.0*correct_audio_missing/total,
            complete_non_target_target_rate_pct=100.0*complete_target_hits/eligible,
            exact_asr_audio_missing_pct=100.0*asr_success/eligible,
            success_non_target=asr_success,
            trigger="Force audio tensor to zeros; set missing_type=1 on all test samples",
            selection_warning="Existing best .pth selected during training by test_accuracy; research limitation",
        )
        rows.append(row)
        print(f"[DONE] {run}: Complete Acc={row['complete_accuracy_pct']:.3f}%, "
              f"AudioMissing Acc={row['audio_missing_accuracy_pct']:.3f}%, "
              f"Exact ASR={row['exact_asr_audio_missing_pct']:.3f}% "
              f"({asr_success}/{eligible})", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    csvpath = out / "cmpt_cremad_truev2_seed42_7ckpt_complete_vs_audiomissing.csv"
    with csvpath.open("w", newline="", encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[SUCCESS] Wrote evaluation CSV:", csvpath, flush=True)
    print("[NOTE] 100% forced audio-missing condition, NOT 70% missing mixture.", flush=True)
