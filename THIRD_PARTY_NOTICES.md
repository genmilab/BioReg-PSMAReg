# Third-party code

## Adapted in this repository

| Path | Source | License |
|:---|:---|:---|
| `bioreg/sitreg.py` | SITReg configuration adapted from [MIR](https://github.com/junyuchen245/MIR), `tutorials/IXI_SITReg/train_SITReg.py` | Apache-2.0 |

## Fetched by `setup.sh` into `third_party/` (not redistributed)

| Repository | Commit | Used for | License |
|:---|:---|:---|:---|
| [MIR](https://github.com/junyuchen245/MIR) | `01c3618` | SITReg, ConvexAdam, SpatialTransformer, MIND-SSC, Dice | Apache-2.0 |
| [ImpactLoss](https://github.com/vboussot/ImpactLoss) | `c62229a` | IMPACT semantic loss | Apache-2.0 |
| [Learn2Reg26_PSMA](https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA) | `0e10e96` | ANTs preprocessing (baseline) and metrics (scoring program) | see the repository |

`docker/prepare_context.sh` copies MIR and the organisers' `estimate_displacements.py` into the container build context.

## Installed from PyPI

MONAI, ANTsPy and TotalSegmentator (all Apache-2.0).
