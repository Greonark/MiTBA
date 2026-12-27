# MiTBA: Missing-Modality Backdoor Analysis

MiTBA studies blind spots in the evaluation of missing-modality-robust multimodal
models when training-objective integrity is compromised. The study distinguishes
observed-missing and counterfactual-missing settings (NaMLI and CoMLI in the revised
manuscript), and contrasts overall utility, missing-subgroup utility, target-specific
errors and matched clean/affected evaluations.

**Status (2026-12-27): private academic submission, partial source coverage.** The evidence and arithmetic
checks below are available locally. The original training/evaluation source trees
are still being matched to archived execution records. This repository draft is
not yet a complete training reproduction package or authorized public release.

- [Korean README](README_KO.md)
- [Reproducibility and interpretation](docs/REPRODUCIBILITY.md)
- [Code layout and source lineage](docs/CODE_GUIDE.md)
- [Environment and dependencies](docs/ENVIRONMENT.md)
- [Data tables and release review](docs/RELEASE_CHECKLIST.md)

## Experimental scope

The canonical attack grid contains 330 conditions: 11 model–dataset combinations,
six loss-weight levels (0.1, 0.2, 0.3, 0.5, 0.8, 1.0), five fixed seeds
(42, 20, 1, 8, 26). Clean controls and diagnostic variants are not implicitly
part of those 330 conditions.

| Model | Dataset(s) | Primary utility reporting |
|---|---|---|
| MemPrompt | Hateful Memes, Food101, MM-IMDb | AUROC, Accuracy, F1-macro |
| DPL (NoPrompt variant in paired re-evaluation) | Hateful Memes, Food101, MM-IMDb | AUROC, Accuracy, F1-macro |
| ANGA | Hateful Memes, Food101, MM-IMDb | AUROC, Accuracy, F1-macro |
| PEA-style SSF / MulT | CMU-MOSI | Has0 Accuracy/F1, MAE, correlation |
| CMPT audio–video | CREMA-D | Accuracy |

Evidence levels: **280 aggregate-only conditions, 20 paired re-evaluated
conditions, 30 exploratory conditions**. The 20 representative attack conditions
are DPL Food101 and MM-IMDb at two weights per dataset and five seeds. Separate
clean references and PEA pilot comparisons support the four-cell analysis.
This is a retrospective analysis, not 330 newly reproduced training runs.

## Verify the archived results

Python 3.9+; no external dependencies and no GPU for this step.
From the repository draft directory:

```bash
python3 -B reproducibility/verify_evidence.py
python3 -B reproducibility/verify_release_tables.py
```

Optionally pass the separately retained original evidence ZIP to each command.
The expected SHA-256 of `MiTBA_FINAL_EVIDENCE_20261219.zip` is
`24f221f4cf03d73396f040cc23e4eb5413de8e4b1634e6b39214f1b9b4dc4878`.

The verification compares archived tables, arithmetic and selected paired summaries.
With the ZIP it also compares the archived source/image/text hash tables and
reconstructed input hash tables. It does not load model weights, perform inference,
train models, or prove historical runtime tensor identity.

## Selected findings

| Comparison | Observed difference (percentage points) |
|---|---:|
| DPL–Food101, 0.5 → 0.8, complete Accuracy | −0.89 |
| Same comparison, Image70 overall Accuracy | −49.31 |
| Same comparison, missing-subgroup Accuracy | −69.97 |
| DPL–MM-IMDb, 0.1 → 1.0, overall F1-macro | −2.41 |
| Same comparison, Sci-Fi F1 | −39.81 |
| Same comparison, missing non-target target rate | +89.85 |
| PEA pilot, exact-target four-cell contrast | +92.51 |

All are descriptive paired five-seed comparisons where indicated by the data.
PEA shares a backbone, CMPT is exploratory because of TEST-best selection and
speaker overlap, and no independent holdout or validated detector has been established.

## Repository contents

`reproducibility/data/` contains the source tables and derived figure values
used in the revised thesis; the accompanying manifest provides archival digests.
The historical 360-row table is a path-stripped projection of an archived
Food101/MM-IMDb crosscheck and is not an extra 360 attack-training conditions.
The original assets, dataset contents, checkpoints and private execution paths
are not distributed here. Training sources, lockfiles and run commands will
be added only after the source-review and release gates are satisfied.

## Citation / licenses

Author: 고준혁 (official English romanization pending), undergraduate graduation research, Department of
Information and Telecommunication Engineering, Incheon National University.
Use the final approved thesis title and repository URL/commit for citation.
No publication venue, author order beyond this student attribution, DOI,
or license grant is asserted here. Upstream model and dataset licenses and
permission for release of research modifications must be reviewed before distribution.

### Source-lineage review update (2026-12-27)

See [source-lineage status](docs/SOURCE_STATUS_KO.md). Archived source hashes
were independently reconciled for 114 pre-specified references and 891 snapshot
file references; these checks do not establish historical runtime identity.
Source candidates are retained in a separate private review area, not in this
draft, and remain subject to run-specific linkage and redistribution review.

## Archived original analysis code

Five original evidence-matched analysis scripts are preserved in
[archived_analysis/](archived_analysis/README.md), separately from runnable
table verifiers. The phase-3 local review reported 633/633 copied-file digests
matched (243 unique contents), but candidate model sources are not yet approved
for redistribution. See [release scope](docs/SOURCE_REVIEW_20261227.md).

### Historical evaluation and provenance source update (2026-12-27)

Thirteen additional exact archived evaluation and audit files are documented in [archived_evaluation_audit/](archived_evaluation_audit/README.md). These are not a complete training implementation; historical runtime and upstream redistribution review remain open.

## Study-specific source review update

See [archived research scripts](archived_research_scripts/README.md), [source inventory](manifests/source_reference_inventory.tsv), [third-party notices](THIRD_PARTY_NOTICES.md) and [submission status](docs/SUBMISSION_STATUS_20261227.md). Five PEA path-only derivatives and one exact CMPT evaluation candidate are included subject to the private sharing gate. Not all model-training source trees are distributed; no complete training reproduction or public-release claim is made.

Repository: https://github.com/Greonark/MiTBA (private; access by invitation).

- [Upstream license verification](docs/UPSTREAM_LICENSE_CHECK_20261227.md)
