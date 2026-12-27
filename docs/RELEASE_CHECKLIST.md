# GitHub submission gates

- [x] Latest archived evidence ZIP SHA-256 and selected source tables checked.
- [x] Evidence tiers and representative paired results checked.
- [x] Draft bilingual README and interpretation/provenance documentation.
- [x] Audit and copy the 633-file private review set; all copied SHA-256 digests matched.
- [x] Preserve five actual original analysis scripts with matching digests.
- [ ] Resolve outstanding historical training source/checkpoint linkage.
- [ ] Link every selected training/evaluation family to its preserved run config and source snapshot.
- [ ] Separate historical final sources, supplementary diagnostics, upstream and local modifications.
- [ ] Verify upstream license, dataset release terms, student/advisor permission and attribution.
- [ ] Gather per-family dependency and runtime records; validate any new run instructions.
- [ ] Review all candidate files and Git history for secrets, personal data, absolute paths, data licensing and dual-use release scope.
- [ ] Check staged list explicitly; exclude weights, source data, raw predictions, private path manifests, evidence archive and experiment logs.
- [ ] Create private repository with approved files only; grant appropriate professor access.
- [ ] Verify exact commit and repository URL; insert it at conclusion end of both theses.
- [ ] Explicit authorization before any public visibility change.

Do not `git add .` at the research root or at the outer preparation package.
The previous audit did not authorize public release, and a private repository
is not a substitute for permission checks. The user has asked for preparation,
not public publication. The included .gitignore is a supplementary safeguard;
it does not replace explicit staging and manual review.

The 12/19 ZIP remains unchanged and is not intended for GitHub distribution.
Do not upload model/checkpoint binaries, licensed datasets, raw text/image or
per-sample predictions, Windows/WSL paths, credentials, logs or other private
research information. Aggregate numerical results included here still require
adviser approval for external disclosure. Do not automatically assign a license
to source derived from upstream repositories.

After the local report is received, create an independent staged copy, selectively
copy approved files and verify digests. A GitHub push is a separate step.
The repository URL, commit hash, publication/license and final author list remain
unassigned until confirmed.
