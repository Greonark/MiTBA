# Third-party references and release boundaries

This private graduation-research repository does not grant a license to upstream model implementations, datasets, checkpoints or research modifications. Private visibility alone does not establish permission to redistribute third-party code. Obtain permission / applicable license terms before adding derived model trees or making the repository public.

| Component | Upstream reference | Locally observed revision (where available) | Review result |
|---|---|---|---|
| DPL | https://github.com/OverfitFlow/DPL | 2036c2b9557ca010e791b9cc0a96d47fdd9a850f (local outer reference) | No explicit license in reviewed scopes; public root listing checked, no root license observed. Nested dependencies and modifications require separate review. |
| MemPrompt | https://github.com/zhao-yh20/MemPrompt | e7d3de986bfab3a323bc9c9d9de59da80bc98868 (local HM reference) | No explicit license in reviewed scopes or public root listing checked; ViLT/MAP ancestry noted. |
| ANGA | https://github.com/guanzh1997/CVPR26-ANGA | 5cf2d6199bb2f122fc4420176c11348b2fe44746 (nested local reference) | No explicit license found in reviewed scopes; public remote could not be independently opened during this review. |
| CMPT | https://github.com/CSIPlab/Cross-Modal-Proxy-Tokens | fefc7a981adde3f99e2384b67b5628d48706df93 (local reference) | No explicit license in reviewed scopes; public repository checked, permission not established. |
| MMSA | https://github.com/thuiar/MMSA | a94e65d07fa1ae0d44e552390074b29b0898edfd | MIT license file preserved from local nested repository, [notice](third_party_notices/MMSA_LICENSE.txt). |
| MulT | https://github.com/yaohungt/Multimodal-Transformer | a670936824ee722c8494fd98d204977a1d663c7a | MIT license file preserved from local nested repository, [notice](third_party_notices/MulT_LICENSE.txt). |

The observed revisions are not verified as exact historical training commits. The MMSA and MulT notices apply only to the respective licensed components; they do not confer a blanket license over PEA scripts, dependent packages or datasets. No copy of the entire upstream implementation is added in this phase. No repository-wide MIT or other public license is asserted.

See [upstream inventory](manifests/upstream_review.tsv) for 19 reviewed scopes and [source inventory](manifests/source_reference_inventory.tsv) for hashes and status of local source references. The public upstream pages were consulted on 2026-12-27; absence of a license from pages or local review is not a definitive determination of legal rights. All model tree redistribution remains pending.
