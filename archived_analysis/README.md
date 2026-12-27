# Archived original analysis source (not portable executables)

These five Python files are byte-identical to the archived December 19 evidence
and their December 27 local review digests. They are retained for traceability,
not as newly implemented training or inference. They require historical
prediction/summary files and private runtime sources that are intentionally not
distributed here. Their syntax has been checked; they have not been executed
against historical inputs in this preparation step.

| Directory | Original evidence group | Historical environment variables | Purpose and limitation |
|---|---|---|---|
| food101_four_cell | ANALYSIS038 | REVISION, EVAL, WORK, OUT | Matches Food101 predictions and computes four cells; needs archived sample-level evidence and source checks. |
| mmimdb_four_cell | ANALYSIS030 | CLEAN, AFFECTED, OUT | Pairs MM-IMDb label-level predictions; uses original split and eligible-pair definition. |
| method_comparison_r1 | ANALYSIS039_R1 | OUT, EVAL, WORK, FOOD, MM | Schema-corrected comparison; relies on preceding analyses and effective config. Requires PyYAML in the historical environment. |
| unified_method | ANALYSIS041 | OUT, PEA, PRE, METHOD | Combines archived PEA predictions and DPL method comparison; retrospective descriptive analysis, not validated detector. |
| food101_complete_aggregation | EVAL011 | EVAL_ROOT, BASE4 | Aggregates complete predictions; **writes into EVAL_ROOT**. Never point it at the preserved original evidence. |

For retrospective re-execution, work only on an independent copy of the complete
authorized historical inputs and a fresh output folder. Several scripts assume
exact archived names, hashes, schemas, and local runtime source layouts; they
are not guaranteed to run against arbitrary datasets. Do not automatically
execute these archived entry points. See source_manifest.tsv for original SHA-256.

For a runnable, no-GPU, table-level verification use the scripts in
reproducibility/. The model implementation and training source trees remain
in a separate private review area pending runtime linkage and license/permission
review. No model weights, raw data, per-sample predictions or local absolute
paths are intentionally included in this repository candidate.
