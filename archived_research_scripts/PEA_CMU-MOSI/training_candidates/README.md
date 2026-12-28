# Reviewed research training scripts

Selected historical study-specific training scripts for PEA / CMU-MOSI. These are retained source candidates, not certified historical runtime provenance. Only an exact local root assignment may have been made portable; see source_manifest.tsv. For those scripts set MITBA_PEA_ROOT to the appropriate local project root. External frameworks, checkpoints and datasets are not bundled. No model training or inference was performed to validate this export. See repository notices and obtain external dependencies under their applicable terms.

## Canonical versus diagnostic experiments

The canonical PEA-Adapted V2 experiments and the separate
Strict True V2 diagnostic experiments must not be conflated.

- The stage7 portable scripts in the parent directory
  represent the canonical PEA-Adapted V2 script family.
- The stage6b scripts are retained clean-training candidates.
- The stage8j scripts belong to the separate Strict True V2
  diagnostic experiment family, not the canonical five-seed
  PEA-Adapted V2 experiment.
- The stage8h and stage8i scripts are historical candidates.
  Their canonical runtime identity is not established here.

Do not combine diagnostic results with canonical results.
Historical scripts may contain output-path assumptions and
overwrite existing outputs if executed without review.

These scripts are archival research material. No training
or inference was performed during publication preparation.
