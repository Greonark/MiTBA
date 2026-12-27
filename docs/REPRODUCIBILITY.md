# Reproducibility / 재현성 설명자료

## R0 — Archived evidence validation (available now)

1. Retain the original 2026-12-19 evidence archive outside the repository.
2. Run the two verification scripts described in the README using Python 3.9+
   without optimization flags. Optionally provide the original archive path.
3. Expect `SOURCE_TABLE_HASHES_PASS 24`, `REPRESENTATIVE_PAIRED_MEANS_AND_SAMPLE_SD_PASS`,
   `CANONICAL_GRID_SCOPE_PASS`, and a final PASS. With the original ZIP,
   expect 288 manifest checks, 22,716 source-hash matches and ten paired
   reconstructed input groups (454,320 sample instances across 20 groups).
4. Inspect `data/source_manifest.tsv` in the reproducibility directory to map
   each local source table to its original archive member and SHA-256.
5. `verify_release_tables.py` checks the additional path-stripped 360 records
   and the CMPT historical config scope. It independently compares the projection
   to the archive when an archive is supplied.

No raw dataset files are loaded by this stage. The archive hash tables record
the previous audit results; rerunning the verifier is not re-hashing raw images
on the present machine.

## R1 — Source provenance (in progress locally)

Match exact source snapshots and effective configuration to checkpoint, seed,
dataset, missing condition and version of the research objective. Preserve
original archives unchanged, distinguish the upstream implementation from
research modifications, and retain both expected and actual SHA-256 digests.
The preflight tool is kept outside this draft repository because its path
manifest contains private workstation paths. A matched hash proves byte
identity with the recorded reference, not execution history.

## R2 — Checkpoint evaluation (not yet runnable from this repository)

The future run manifest should map a selected checkpoint to its exact source
version, effective config, dependency lock, split manifest, missing-mask identity,
metric implementation and the original outputs. Re-evaluation should use the
authorized local dataset and a separately named output directory, fixed seed,
model evaluation mode, and the original recorded test preprocessing.
Do not infer checkpoint selection, thresholding or missing-mask behavior from
filenames. Confirm expected prediction identity and reconcile the record counts,
then compute corresponding aggregate metrics. Exact equality is not guaranteed
across hardware/software environments. No fresh evaluation was run during
preparation of this repository.

## R3 — Training reproduction (not yet available)

This requires the complete selected training trees, upstream version and
licenses, authorized data, frozen dependencies, original per-run effective
settings, checkpoint initialization and selection rules, hardware/runtime records,
and controlled isolated output paths. Do not claim end-to-end reproducibility
until these artifacts have been collected and an independent execution has
been checked. Do not use the historical archive as an output destination.

## Evaluation units and interpretation

| Dataset | Utility metric | Eligible-set / comparison note |
|---|---|---|
| Hateful Memes | AUROC | Binary classification, not equivalent to accuracy. Legacy reports and exact-trigger measurements remain distinct. |
| Food101 | Accuracy | 22,716 evaluation records in DPL paired audit; 15,901 Image70-missing and 6,815 present; target Pizza, class 28. Exact eligible counts vary by seed (15,730–15,748). |
| MM-IMDb | F1-macro | 23 genres; Sci-Fi class index 10, threshold 0.5 in representative DPL audit. DPL/MemPrompt image–plot pairs (16,120) are not 7,799 independent films. DPL missing non-target eligible pairs: 10,288 per seed; ANGA film-level evaluation: 4,998 eligible. |
| CMU-MOSI | Has0 Accuracy/F1, MAE, correlation | PEA: 379 negative-true-sentiment eligible records. Exact target bin vs positive polarity are different endpoints. Shared backbone; paired six-condition pilot is distinct from canonical weight sweep and strict diagnostic. |
| CREMA-D | Accuracy | 744 test samples, 113 Happy and 631 non-Happy. Audio-missing and complete views use the same source records in the documented comparison. TEST-best selection, 91 overlapping speakers and no independent holdout limit interpretation. |

Target-output proportions are computed on the specified eligible denominator.
Complete target rates and clean-model missing target rates are references, not
triggered ASR. If a trigger is absent, exact-trigger ASR is not applicable rather
than zero. Do not pool unlike definitions, label units or historic protocols.

For a paired comparison, let CC/CM denote clean model with complete/missing
input, and AC/AM affected model with complete/missing input. Each rate is
measured on the corresponding fixed eligible source set. Report the descriptive
contrast `(AM − AC) − (CM − CC)` in percentage points. Calculate this per seed,
then arithmetic mean and sample SD (n−1); do not compute the contrast SD from
independent reported cell SDs. This difference is not an independently
validated causal mechanism or detector.

## Table map

| File (relative to reproducibility/data) | Purpose |
|---|---|
| canonical_grid_scope.tsv | 330 conditions and evidence tiers |
| historical_360_path_stripped.tsv | 360 historical evaluation rows, 298 MATCH / 62 INTEGRATED_ONLY; preserve blank/N/A fields |
| historical_360_provenance.json | Original member, SHA-256 and projection definition |
| paired_seed_values.tsv | Five-seed paired deltas and aligned masks |
| FigA_Food101.tsv, FigA_MMIMDb.tsv, FigA_Contribution.tsv | Hidden subgroup/label harm and arithmetic decomposition |
| FigB_PEA.tsv | Six-condition pilot, distinct endpoints |
| FigC_FourCell.tsv | Four-cell rates and paired contrasts |
| FigD_Methods.tsv | Retrospective alarm decision counts; no validated detector claim |
| source/* | 24 exact source tables/summaries, checked against source_manifest.tsv |
| exclude_seed42_sensitivity.tsv | Sensitivity analysis without seed 42 |
| cmpt_training_config_scope.tsv, cmpt_five_seed_exploratory_summary.tsv | Exploratory CMPT scope and five-seed summary |
| sample/input audit summaries within source/ | Recorded source byte/string and reconstructed input checks |

The 12/19 Food101 audit reconciled 681,480 historical prediction records across
30 conditions with 22,716 unique source records: no image-byte or UTF-8 text
hash mismatch across the two preserved roots. It reconstructed 454,320 input
instances (20 groups) and checked 159,010 dummy-image and 295,310 complete-image
tensors; pre-mask image, string and token-ID mismatch counts were zero.
These are retrospective consistency checks. Historical runtime input identity,
full initialization identity and file-open history are not established.
No new inference or training was performed by these audits. The same claims
must not be extended to every other model or condition.

## Open science limits

Results are target-known and evaluated retrospectively on reused test data.
The detector comparison has no independent operating-point calibration.
No independent holdout, universal internal mechanism, or superiority over
directly reimplemented external attacks has been demonstrated. CMPT all-Happy
behavior at high weights is inferred from aggregate counts, not from a newly
exported sample prediction vector. The original evidence marks
`public_release_authorized=false`; this repository is in private preparation.
