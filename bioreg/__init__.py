"""BioReg: biomarker-preserving registration of whole-body PSMA PET/CT (Learn2Reg 2026 PSMAReg).

Importing the package makes the third-party code fetched by setup.sh importable: MIR (SITReg,
ConvexAdam, SpatialTransformer) and the organisers' baseline module estimate_displacements.
"""
import sys

from . import paths

for _p in (paths.BASELINE_DIR, paths.MIR_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)
