# Code and source-selection guide / 소스코드 설명자료

## What is available
The repository draft contains two pure-standard-library verification scripts
and selected study tables, plus five exact archived analysis scripts in archived_analysis/ (see its README). The 12/19 evidence ZIP also contains 25 Python scripts
from past evaluation, analysis, audit and preparation work. Their archive
member paths and SHA-256 values have been indexed privately. These scripts
are not all training code, and their presence does not imply full historical
runtime provenance. Some preparation scripts historically created queues or
output directories. Do not execute them without checking their path assumptions.

| Evidence group | Role of archived code | Selection note |
|---|---|---|
| EVAL011 | DPL Food101 complete evaluation and aggregation | Match model/config and output artifacts |
| EVAL037 | Food101 clean re-evaluation and audit | Match 5 seeds and effective config |
| ANALYSIS038 | Food101 four-cell analysis | Use final schema and source hashes |
| EVAL014/EVAL029 | MM-IMDb affected/clean evaluation and audit | Model and split-specific pair IDs |
| ANALYSIS030 | MM-IMDb four-cell analysis | Preserve distinct schema |
| EVAL018 | PEA six-condition evaluation and locked model builder | Pilot; not canonical sweep source |
| ANALYSIS039_R1 | Method comparison, schema repair | compare_methods_original.py superseded; do not select as final |
| PREFLIGHT040 / ANALYSIS041 | PEA integration, unified comparison | Retrospective diagnoses only |
| AUDIT042–047 | Source lineage, data wiring, sample/input hashes | Retrospective evidence audits |
| TRAIN034 | queue preparation for new Food101 clean replications | Not a full implementation, do not replay automatically |
| AUDIT045 | evidence package integration | Private absolute paths; audit code |

## Final source selection by model (pending local verification)
- **DPL**: keep the Food101 audited local implementation separate from historical
  DPL snapshots; the evidence includes changes between snapshots. Verify entry
  point, config, modules, datasets, datamodules, vision implementation and
  archived four new clean snapshots. Do not reuse their verified hashes as
  proof for every historical DPL model.
- **MemPrompt**: identify separate local/Hateful Memes and archived Food101/MM-IMDb
  canonical sources via recorded run links, not simply the latest MemPrompt tree.
  Verify original upstream version and the actual variant corresponding to each
  training/evaluation family.
- **ANGA**: distinguish the resumable Food101 family, sealed MM-IMDb family and
  Hateful Memes run lineage. Match their checkpoint and script/config metadata.
- **PEA**: the sealed seed42 adapted-V2 source hash and four additional seed
  candidate paths are recorded privately. Validate Clean source, shared backbone
  identity, formal replication sources and evaluation builder. Exclude the
  separate stage8j strict diagnostic from canonical PEA results.
- **CMPT**: locate original Clean, True V2 and extra evaluation script candidates;
  verify each recorded training config. Mark the results exploratory and do not
  claim independent test generalization.

## Proposed final tree, not yet populated

```text
README.md
README_KO.md
docs/
reproducibility/        # present: verifiers, numerical tables
src/                    # pending: rights-reviewed source / upstream references
configs/                # pending: exact effective configs, sanitized portable copies
environments/           # pending: per-family frozen dependencies
manifests/              # pending: relative source paths, digests, run IDs, commit references
tests/                  # pending: smoke tests that do not change original evidence
THIRD_PARTY_NOTICES.md   # pending: license verification
```

The final code mapping should include model, dataset, protocol generation,
condition, seed, weight, exact source path relative to release tree,
upstream commit/version, original digest, staged digest, configuration digest,
checkpoint reference (not weight contents), linked evidence, and limitations.
Do not merge differing implementations under one name. Store private original
path mapping and raw checkpoint references outside the published version.

When an original file must remain unmodified, retain its original SHA-256 in the
private manifest. If a portable derivative removes local paths, record the
derivative SHA-256 and a reviewable change description. A changed file is not
byte-identical to historical source. Only approved rights-reviewed files belong
in the final stage. Do not execute unknown serialized checkpoints.
