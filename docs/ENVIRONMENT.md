# Environment and dependency records

## Current numerical verification
Python 3.9 or newer, standard library only. Run without `-O` because verification
uses assertions. No CUDA, torch, datasets, internet or conda required.

## Historical settings (specific scopes only)
| Scope | Recorded information | Not yet verified |
|---|---|---|
| DPL Food101 new clean seeds 20,1,8,26 | 20 epochs recorded; Image70 (0.7, image missing) effective train/val mask references checked; frozen-scope tensor agreement recorded. Four locked configuration digests included in local preflight | Do not extend these to all historical DPL variants. Exact package lock and runtime environment to be recovered. |
| PEA CMU-MOSI formal adapted family | Historical handoff: local WSL RTX 5070, Python 3.10, PyTorch 2.7.1+cu128, MMSA; shared backbone, batch 16, lr 0.002, weight decay 0.005, max epochs 100, early-stop patience 8 | Recheck each frozen source/run config, dependency versions and strict-vs-adapted distinctions. |
| CMPT CREMA-D | Historical handoff: local WSL RTX 5070, Python 3.10 and PyTorch 2.7.1+cu128; 35 configuration records include 20 epochs and batch 4 | Check actual config, dependencies, TEST-best and data-split provenance. |
| MemPrompt / ANGA and other DPL historical runs | WSL and archived cloud execution families | Do not guess a unified package set or hardware setting. Obtain archived requirements and exact logs. |

The forthcoming dependency audit will identify Python/torch/CUDA versions,
model-family environment names, upstream repository revisions, runtime GPU
records, exact configuration files and preprocessing versions. No requirements.txt
for training is fabricated from current cloud packages. A frozen environment
export, if available, must be reviewed for absolute paths, internal channels,
tokens and proprietary packages before release. Historical package lists can
differ from today's local environment; distinguish the two.

Do not install or change packages in the original research environments as
part of source selection. Any later smoke test should use a separate environment
and new output directory.
