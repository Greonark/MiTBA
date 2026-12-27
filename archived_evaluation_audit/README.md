# Historical evaluation and provenance audit code

These 13 original research files match byte-for-byte both the December 19
evidence ZIP and the December 27 local review digests. Their syntax and basic
static screening passed. This is **archival code**, not a newly reproduced
runtime or turnkey training/evaluation package. See source_manifest.tsv.

- EVAL037: DPL Food101 clean matched re-evaluation and independent audit.
- EVAL014 / EVAL029: affected and clean DPL MM-IMDb evaluations and audits.
- EVAL018: PEA six-condition evaluation and archived locked model builder (pilot).
- AUDIT042 / AUDIT043: Food101 source and checkpoint lineage audits.
- AUDIT045: original evidence integration.
- AUDIT046 / AUDIT047: sample byte/string hashing and reconstructed input tensor auditing.

These programs may load checkpoints, use GPU, write outputs, and assume exact
historic configuration and directory structures. Do not execute by default.
Use only authorized copies of required source trees, inputs and weights,
distinct from the original archive. Their archived environments and data are
not included. The original code that has path-screen flags is retained
separately and not silently substituted. Neither an archived script nor passing
static checks proves historical runtime identity. Full model training source
selection and redistribution permissions remain under review. The retrospective
method comparison does not establish independent detector validation.

The independently runnable table-level validators remain under reproducibility/.
