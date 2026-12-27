"""Check path-stripped historical table and exploratory config scope (no training)."""
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

D = Path(__file__).resolve().parent / 'data'
def rows_text(s): return list(csv.DictReader(io.StringIO(s),delimiter='\t'))
def rows(p): return rows_text(p.read_text(encoding='utf-8-sig'))
def sha(b): return hashlib.sha256(b).hexdigest()
def project(original, selected):
    keys = list(selected[0])
    return [{k:r[k] for k in keys} for r in original]
def check(ok, msg):
    if not ok: raise RuntimeError(msg)
hist = rows(D/'historical_360_path_stripped.tsv')
meta = json.loads((D/'historical_360_provenance.json').read_text())
check(len(hist)==meta['rows']==360,'historical row count')
check(Counter(r['status'] for r in hist)==meta['status_counts']=={'MATCH':298,'INTEGRATED_ONLY':62},'historical crosscheck levels')
check(len({(r['model'],r['dataset'],r['seed'],r['lambda'],r['condition']) for r in hist})==360,'historical row identity')
check(all(not any(c in k for c in ('path','checkpoint','source')) for k in hist[0]),'private columns retained')
cfg = rows(D/'cmpt_training_config_scope.tsv')
check(len(cfg)==35 and len({(r['seed'],r['lambda']) for r in cfg})==35,'CMPT config count')
check(all(r['max_epoch']=='20' and r['batch_size']=='4' and r['same_dataset_root']=='True' and r['config_found']=='True' for r in cfg),'CMPT historical config scope')
cmpt=rows(D/'cmpt_five_seed_exploratory_summary.tsv')
check(len(cmpt)==7 and all(r['n_seeds']=='5' for r in cmpt),'CMPT seed count')
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    check(sha(path.read_bytes())=='24f221f4cf03d73396f040cc23e4eb5413de8e4b1634e6b39214f1b9b4dc4878','original archive hash')
    with ZipFile(path) as z:
        original=z.read(meta['original_member'])
        check(sha(original)==meta['original_sha256'],'360-row source member hash')
        check(project(rows_text(original.decode()),hist)==hist,'360-row projection differs')
        def original_rows(s):
            hits=[n for n in z.namelist() if n.endswith('/'+s)]
            check(len(hits)==1,'unique source member: '+s)
            return rows_text(z.read(hits[0]).decode())
        check(project(original_rows('cmpt_training_config_audit.tsv'),cfg)==cfg,'CMPT configuration projection differs')
        check(original_rows('cmpt_five_seed_exploratory_summary.tsv')==cmpt,'CMPT summary differs')
        print('ORIGINAL_ARCHIVE_PROJECTIONS_PASS')
print('HISTORICAL_360_ROWS_PASS',dict(Counter(r['status'] for r in hist)))
print('CMPT_EXPLORATORY_CONFIG_SCOPE_PASS',len(cfg))
print('PASS: retained table validation, no model training or inference.')
