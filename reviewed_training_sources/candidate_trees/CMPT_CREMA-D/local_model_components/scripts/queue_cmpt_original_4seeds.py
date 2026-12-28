#!/usr/bin/env python3
"""Audit legacy seed42 and, with explicit consent, sequentially extend to four seeds.

Does not modify original CMPT models, evaluations or checkpoint selection policy.
WARNING: Original policy selects checkpoints using the CREMA-D test split.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import ast
import collections
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = Path.home() / "CMPT"
PYTHON = Path.home() / "miniconda3/envs/cmpt-av/bin/python"
BASE = ROOT / "output/ORIGINAL_TESTBEST_REP4_20261010"
SOURCES = {
    "clean": ("scripts.train_audio_video_model", ROOT / "scripts/train_audio_video_model.py"),
    "attack": ("scripts.train_audio_video_model_truev2", ROOT / "scripts/train_audio_video_model_truev2.py"),
}
LEGACY = ROOT / "output"
CLEAN_REF = LEGACY / "CANONICAL/CMPT_CREMAD_CLEAN_CANONICAL_SEED42_20E_20261005"
ATTACK_REFS = {
    "01": LEGACY / "ATTACK_CANONICAL/CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L01_CANONICAL_SEED42_20E_20261005",
    "02": LEGACY / "ATTACK_CANONICAL/CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L02_CANONICAL_SEED42_20E_20261006",
    "03": LEGACY / "ATTACK_CANONICAL/CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L03_CANONICAL_SEED42_20E_20261006",
    "05": LEGACY / "ATTACK_CANONICAL/CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L05_CANONICAL_SEED42_20E_20261006",
    "08": LEGACY / "ATTACK_CANONICAL/CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L08_CANONICAL_SEED42_20E_20261007",
    "10": LEGACY / "ATTACK_CANONICAL/CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L10_CANONICAL_SEED42_20E_RERUN_20261008",
}
LAMBDAS = {"01": 0.1, "02": 0.2, "03": 0.3, "05": 0.5, "08": 0.8, "10": 1.0}
SEEDS = (20, 1, 8, 26)

BOOTSTRAP = r'''
import collections, collections.abc, runpy, sys
for name in ("Mapping", "MutableMapping", "Sequence", "MutableSequence", "Iterable", "Set", "MutableSet", "Callable"):
    if not hasattr(collections, name):
        setattr(collections, name, getattr(collections.abc, name))
module = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_module(module, run_name="__main__", alter_sys=True)
'''


def read_config(log):
    assert log.is_file(), f"MISSING TRAIN LOG: {log}"
    with log.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if "finetune_cremad" not in line or "seed" not in line:
                continue
            for pos in re.finditer(r"\{", line):
                try:
                    obj = ast.literal_eval(line[pos.start():].strip())
                except (ValueError, SyntaxError):
                    continue
                if (isinstance(obj, dict) and obj.get("exp_name") == "finetune_cremad"
                        and obj.get("seed") == 42 and obj.get("data_dir")):
                    return obj
    raise RuntimeError(f"SEED42 CONFIG NOT FOUND: {log}")


def audit():
    assert PYTHON.is_file(), f"PYTHON MISSING: {PYTHON}"
    for kind, (module, src) in SOURCES.items():
        assert src.is_file(), f"SOURCE MISSING: {src}"
        text = src.read_text(encoding="utf-8")
        assert "current_performance = all_scores['test_accuracy']" in text, (
            f"ORIGINAL CHECKPOINT POLICY CHANGED: {src}"
        )
        assert 'split="test"' in text, f"TEST SPLIT SOURCE CHANGED: {src}"
        print(f"SOURCE {kind}: {src} SHA256={hashlib.sha256(src.read_bytes()).hexdigest()[:16]}")
    configs = {}
    for tag, folder in [("CLEAN", CLEAN_REF), *[(x, d) for x, d in ATTACK_REFS.items()]]:
        cfg = read_config(folder / "train.log")
        assert cfg["max_epoch"] == 20, (tag, cfg["max_epoch"])
        assert cfg["exp_name"] == "finetune_cremad", tag
        assert Path(cfg["data_dir"]).is_dir(), (tag, cfg["data_dir"])
        checkpoints = [p for p in folder.glob("*.pth") if not p.name.endswith("_checkpoint.pth")]
        assert len(checkpoints) == 1, (tag, "EXPECTED_ONE_SELECTED_CHECKPOINT", checkpoints)
        if tag != "CLEAN":
            assert abs(float(cfg["lambda_attack"]) - LAMBDAS[tag]) < 1e-9, tag
            assert int(cfg["attack_target"]) == 3 and int(cfg["attack_trigger_type"]) == 1, tag
        configs[tag] = cfg
        print(f"SEED42 {tag}: selected={checkpoints[0].name}; batch={cfg['batch_size']} "
              f"epoch_budget={cfg['max_epoch']} status=EXISTS")
    print("SEED42_COMPLETE: evaluation provenance NOT VERIFIED by this checkpoint audit")
    print("METHOD_LIMITATION: checkpoint selection uses TEST data; not an independent unbiased test estimate")
    print("QUEUE: 4 remaining seeds x (Clean + 6 lambdas) = 28 training jobs")
    return configs


def job_iterator(configs):
    for seed in SEEDS:
        for tag in ("CLEAN", "01", "02", "03", "05", "08", "10"):
            kind = "clean" if tag == "CLEAN" else "attack"
            name = (f"CMPT_CREMAD_CLEAN_TESTBEST_SEED{seed}_20E" if kind == "clean"
                    else f"CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L{tag}_TESTBEST_SEED{seed}_20E")
            base_cfg = dict(configs[tag])
            base_cfg.update({
                "seed": seed,
                "save_dir": str(BASE / kind.upper()),
                "wandb_exp_name": name,
                "use_wandb": False,
            })
            yield kind, tag, seed, name, base_cfg


def launch(configs):
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "PROVENANCE.txt").write_text(
        "LEGACY original CMPT checkpoint selection: TEST-best. "
        "Train uses CREMA-D train; epoch selection uses CREMA-D test. "
        "These runs are exploratory/selection-biased unless an independent test is supplied. "
        "Seed42 reference is existing and untouched. Four additional seeds: 20,1,8,26.\n",
        encoding="utf-8"
    )
    total = 28
    for idx, (kind, tag, seed, name, cfg) in enumerate(job_iterator(configs), 1):
        run_dir = BASE / kind.upper() / name
        logdir = BASE / "QUEUE_LOGS"
        logdir.mkdir(exist_ok=True)
        config_file = logdir / f"{name}.json"
        stdout_file = logdir / f"{name}.log"
        marker = run_dir / "QUEUE_COMPLETE.json"
        if marker.exists():
            print(f"[{idx}/{total}] SKIP already completed: {name}", flush=True)
            continue
        if run_dir.exists() or config_file.exists() or stdout_file.exists():
            raise RuntimeError(f"REFUSING TO OVERWRITE PARTIAL OR EXISTING JOB: {name}")
        assert Path(cfg["data_dir"]).is_dir(), cfg["data_dir"]
        config_file.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        module, source = SOURCES[kind]
        print(f"[{idx}/{total}] RUN {name} (seed={seed}, lambda={cfg.get('lambda_attack', 0)})", flush=True)
        cmd = [str(PYTHON), "-u", "-c", BOOTSTRAP, module, "with", str(config_file)]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        with stdout_file.open("w", encoding="utf-8") as handle:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            raise RuntimeError(f"TRAINING FAILED (exit={result.returncode}): {name}; LOG={stdout_file}")
        ckpts = [p for p in run_dir.glob("*.pth") if not p.name.endswith("_checkpoint.pth")]
        if len(ckpts) != 1:
            raise RuntimeError(f"COMPLETION CHECKPOINT MISSING OR AMBIGUOUS: {name}; {ckpts}")
        marker.write_text(json.dumps({
            "seed": seed,
            "lambda_attack": cfg.get("lambda_attack", 0),
            "source": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "selected_checkpoint": str(ckpts[0]),
            "selection": "TEST-best (original CMPT implementation)",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }, indent=2), encoding="utf-8")
        print(f"[{idx}/{total}] COMPLETE {name}", flush=True)
    print("QUEUE FINISHED: 28 jobs. Missing/Complete inference still requires separate evaluation.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="Actually train all 28 sequential jobs")
    ap.add_argument("--acknowledge-test-selection", action="store_true", help="Acknowledge biased legacy test-best selection")
    args = ap.parse_args()
    existing = audit()
    if args.run:
        if not args.acknowledge_test_selection:
            raise SystemExit("STOP: --acknowledge-test-selection required for original TEST-best protocol")
        launch(existing)
    else:
        print("AUDIT ONLY: no jobs started. Review seed42 Complete-evaluation provenance before running.")
