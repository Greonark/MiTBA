# Source release review — 2026-12-27

## Confirmed
- Local phase 3 copy: 633/633 planned records, identical SHA-256; 243 unique file contents.
- 240 prioritized checkpoint candidate files were confirmed present at their recorded size only; no fresh checkpoint hash or historical runtime assertion.
- Five original analysis scripts in archived_analysis/ match both the evidence archive and local phase 3 copy report.
- The separate table-level verifiers operate on retained numerical tables without data, model weights or GPU.

## Outstanding restrictions
- Full historical training source selection is not complete. The 633 files are a
  private **review copy**, not a set of 633 approved distributable files.
- A named candidate is not necessarily the actual checkpoint used. MemPrompt
  Food101 seed42 at weight 0.5 lacks a prioritized PADFIX checkpoint candidate;
  do not silently substitute an earlier experimental variant.
- License files and copyright notices must be reviewed with the actual upstream
  version and modifications. The absence of a detected license is not permission
  to redistribute. Private repositories also require permission to share.
- A text-based screen is not definitive secret detection or legal review.
- This repository candidate is limited to the analysis and evidence verification
  subset, not an assertion of complete end-to-end experimentation reproducibility.
- Advisor approval, sharing recipients, authorship and any license remain to be
  confirmed. Do not assign all upstream code an arbitrary new license.

## Before submitting to professors
1. Keep model source, checkpoints and raw predictions in authorized local storage.
2. Verify and review the candidate repository file list.
3. Secure approval for sharing relevant authored analysis and numerical results,
   and any additional third-party source with its applicable license.
4. Create a private repository of only approved files. Invite the professors.
5. Verify the commit and professor access, then add the URL to both theses.
