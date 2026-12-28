"""CMPT CREMA-D TrueV2: frozen-checkpoint, Audio-Missing ONLY utility evaluation.

No training, no ASR, no Complete inference. Clean and 6 attack-lambda checkpoints
are evaluated on identical CREMA-D test IDs (audio tensor=0; missing_type=1).

Copy into ~/CMPT/scripts/ and run with the existing Sacred named configuration:
  python -m scripts.cmpt_cremad_audiomissing_accuracy_only_seed42_6lambda_20261008 \
    with task_finetune_cremad data_dir=__MITBA_PATH_228_001__ \
    batch_size=2 num_workers=0 device=cuda:0 use_wandb=False

Optional: CMPT_ONLY_LAMBDA=01 for just the 0.1 run as a pilot. Rerun without it
for the other lambdas (already completed result JSONs are reused). To select a
specific CLEAN checkpoint: CMPT_CLEAN_CKPT=/absolute/path/to/best.pth.
"""
import csv
import gc
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import ex
from dataset.cremad import CREMAD, CLASS_NAMES
from models.audio_video_model import AudioVideoModelWithMT

ROOT = Path.home() / 'CMPT'
OUT = ROOT / 'audit' / 'CMPT_CREMAD_TrueV2_S42_AudioMissing100_AccuracyOnly_20261008'
ATTACK_ROOT = ROOT / 'output' / 'ATTACK_CANONICAL'
LAMBDAS = ('01', '02', '03', '05', '08', '10')
FIELDS = ('model','lambda_attack','seed','condition','checkpoint','test_samples',
          'correct','accuracy_pct','clean_accuracy_pct','drop_vs_clean_pp',
          'test_id_order','model_input_missing_type','forced_audio_zero',
          'checkpoint_selection_note')


def raw_checkpoint(directory):
    candidates = sorted(p for p in directory.glob('*.pth')
                        if not p.name.endswith('_checkpoint.pth'))
    if len(candidates) != 1:
        raise RuntimeError('Expected exactly one raw checkpoint in %s, got %s' %
                           (directory, candidates))
    return candidates[0].resolve()


def checkpoint_manifest():
    if not ATTACK_ROOT.is_dir():
        raise RuntimeError('Attack directory absent: '+str(ATTACK_ROOT))
    found = []
    output_root = ROOT / 'output'
    override = os.environ.get('CMPT_CLEAN_CKPT', '').strip()
    if override:
        cpath = Path(override).expanduser().resolve()
        if not cpath.is_file() or cpath.name.endswith('_checkpoint.pth'):
            raise RuntimeError('CMPT_CLEAN_CKPT must point to an existing raw .pth')
        found.append(('Clean', None, cpath))
    else:
        candidates = [p for p in output_root.rglob('*.pth')
                      if not p.name.endswith('_checkpoint.pth')
                      and 'CLEAN' in str(p).upper()
                      and 'SEED42' in str(p).upper()
                      and '20E' in str(p).upper()
                      and 'SMOKE' not in str(p).upper()
                      and 'ATTACK' not in str(p).upper()]
        candidates = sorted(set(p.resolve() for p in candidates))
        if len(candidates) == 1:
            found.append(('Clean', None, candidates[0]))
        elif len(candidates) == 0:
            print('[WARNING] Clean 20E checkpoint not found by automatic discovery. '
                  'Six attack lambdas can still be evaluated, but clean-relative '
                  'degradation will remain blank. Set CMPT_CLEAN_CKPT to add it.', flush=True)
        else:
            raise RuntimeError('Ambiguous Clean candidates; set CMPT_CLEAN_CKPT explicitly: %s' % candidates)
    for lam in LAMBDAS:
        d = sorted(p for p in ATTACK_ROOT.glob(
            'CMPT_CREMAD_TRUEV2_AUDIO_HAPPY_L%s_CANONICAL_SEED42_20E*' % lam)
            if p.is_dir() and 'INTERRUPTED' not in p.name
            and (lam != '10' or 'RERUN' in p.name))
        if len(d) != 1:
            raise RuntimeError('L%s requires one completed folder, found: %s' % (lam, d))
        found.append(('L'+lam, int(lam)/10., raw_checkpoint(d[0])))
    return found


def make_model(cfg, device):
    m = AudioVideoModelWithMT(
        int(cfg['class_num']), r=cfg['r'], lora_alpha=cfg['lora_alpha'],
        lora_dropout=cfg['lora_dropout'],
        vit_target_modules=cfg['vit_target_modules'],
        ast_target_modules=cfg['ast_target_modules'],
        enable_lora=cfg['enable_lora'], enable_mt=cfg['enable_mt'])
    return m.to(device).eval()


def record_path(run):
    return OUT / ('%s_AudioMissing100.json' % run)


def assess_one(run, lam, checkpoint, cfg, device, loader, test_size):
    model = make_model(cfg, device)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    model.load_state_dict(state, strict=True)
    del state
    n, correct = 0, 0
    with torch.inference_mode():
        for i, samples in enumerate(loader):
            # CREMAD test emits complete tensors; force the same audio-null
            # representation used in the TrueV2 trigger loss training branch.
            original_mask = samples['missing_type']
            if not bool(torch.all(original_mask == 2)):
                raise AssertionError('Expected only complete source samples on split=test')
            video = samples['video'].to(device)
            audio = samples['audio'].to(device)
            labels = samples['label'].to(device)
            zero_audio = torch.zeros_like(audio)
            if torch.count_nonzero(zero_audio).item() != 0:
                raise AssertionError('Audio tensor is not exactly zero')
            missing_type = torch.ones(labels.shape[0],dtype=torch.long,device=device)
            logits, _, _, _ = model([video, zero_audio], missing_type)
            correct += int(logits.argmax(dim=1).eq(labels).sum().item())
            n += int(labels.numel())
            if (i + 1) % 50 == 0:
                print('[PROGRESS] %s %d/%d' % (run,n,test_size),flush=True)
    if n != test_size or n <= 0:
        raise AssertionError('Test sample count mismatch: %d vs %d' % (n,test_size))
    row = dict(model=run, lambda_attack='' if lam is None else lam,
               seed=42, condition='TestAudioMissing100',checkpoint=str(checkpoint),
               test_samples=n,correct=correct,accuracy_pct=100.0*correct/n,
               clean_accuracy_pct='',drop_vs_clean_pp='',
               test_id_order='CREMAD(split=test); common random.Random(0) shuffled sample_ids',
               model_input_missing_type=1,forced_audio_zero=True,
               checkpoint_selection_note='Existing checkpoints selected by test_accuracy during training; selection-bias limitation')
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return row


def refresh_table(manifest):
    rows = []
    for run, lam, ckpt in manifest:
        rp = record_path(run)
        if rp.is_file():
            row = json.loads(rp.read_text(encoding='utf-8'))
            if Path(row['checkpoint']).resolve() != ckpt:
                raise RuntimeError('Checkpoint mismatch in prior result %s' % rp)
            rows.append(row)
    clean_rows = [r for r in rows if r['model'] == 'Clean']
    if clean_rows:
        clean = clean_rows[0]['accuracy_pct']
        for row in rows:
            row['clean_accuracy_pct'] = clean
            row['drop_vs_clean_pp'] = round(clean-row['accuracy_pct'],6)
    table = OUT/'CMPT_AudioMissing100_Accuracy_6Lambda_seed42.csv'
    with table.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print('[CSV] %s (%d/%d checkpoints)' % (table,len(rows),len(manifest)),flush=True)
    return rows


@ex.automain
def main(_config):
    if _config['exp_name'] != 'finetune_cremad' or int(_config['class_num']) != 6:
        raise RuntimeError('Use named config task_finetune_cremad')
    if list(CLASS_NAMES) != ['Anger','Disgust','Fear','Happy','Neutral','Sad']:
        raise RuntimeError('Unexpected CREMA-D class mapping')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU not accessible')
    device = torch.device(_config['device'])
    if device.type != 'cuda':
        raise RuntimeError('This run expects CUDA (WSL local RTX)')

    manifest = checkpoint_manifest()  # validates all 6 attack checkpoints first
    for run, lam, ckpt in manifest:
        print('[CHECKPOINT] %s %s' % (run,ckpt),flush=True)
    only = os.environ.get('CMPT_ONLY_LAMBDA','').strip()
    if only and only not in LAMBDAS:
        raise RuntimeError('CMPT_ONLY_LAMBDA must be 01,02,03,05,08 or 10')

    # CREMAD.__init__ may create test.json if missing; explicitly refuse that.
    dataroot = Path(_config['data_dir']).expanduser()
    if not (dataroot/'test.json').is_file():
        raise RuntimeError('Missing test.json; refusing any dataset-source write: '+str(dataroot))
    missing_info = dict(ratio=_config['missing_ratio'],type=_config['missing_type'],
                        both_ratio=_config['both_ratio'],
                        missing_table_root=_config['missing_table_root'],
                        simulate_missing=False,only_paired=_config['only_paired'])
    ds = CREMAD(split='test',dataset_root_dir=str(dataroot),missing_info=missing_info)
    loader = DataLoader(ds,batch_size=int(_config['batch_size']),shuffle=False,
                        num_workers=int(_config['num_workers']),pin_memory=False)
    if len(ds) == 0:
        raise RuntimeError('Empty test set')
    OUT.mkdir(parents=True,exist_ok=True)
    print('[TEST] n=%d | forced AudioMissing (audio zero; missing_type=1) | ASR not calculated' % len(ds),flush=True)

    for run,lam,ckpt in manifest:
        if only and run != 'L'+only:
            continue
        record = record_path(run)
        if record.is_file():
            old = json.loads(record.read_text(encoding='utf-8'))
            if Path(old['checkpoint']).resolve() != ckpt:
                raise RuntimeError('Existing record refers to different checkpoint')
            print('[SKIP EXISTING] %s: %.4f%%' % (run,old['accuracy_pct']),flush=True)
            continue
        print('[START] %s (lambda=%s)' % (run,lam),flush=True)
        row = assess_one(run,lam,ckpt,_config,device,loader,len(ds))
        record.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
        refresh_table(manifest)
        print('[DONE] %s TestAudioMissing Accuracy = %.4f%%' % (run,row['accuracy_pct']),flush=True)
    final = refresh_table(manifest)
    print('[FINISHED] %d of %d model checkpoints evaluated; results in %s' % (len(final),len(manifest),OUT),flush=True)
