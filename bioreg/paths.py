"""Locations of the data, outputs, weights and third-party code.

Defaults are folders in the repository root; set BIOREG_DATA, BIOREG_OUTPUTS or BIOREG_WEIGHTS
to use other locations.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA = os.environ.get("BIOREG_DATA", os.path.join(REPO, "data"))
OUTPUTS = os.environ.get("BIOREG_OUTPUTS", os.path.join(REPO, "outputs"))
WEIGHTS = os.environ.get("BIOREG_WEIGHTS", os.path.join(REPO, "weights"))

DATASET_JSON = os.path.join(DATA, "PSMAReg_dataset.json")
HOLDOUT_JSON = os.path.join(OUTPUTS, "holdout16.json")      # written by train/make_split.py

THIRD_PARTY = os.path.join(REPO, "third_party")              # filled by setup.sh
MIR_SRC = os.path.join(THIRD_PARTY, "MIR", "src")
IMPACT_DIR = os.path.join(THIRD_PARTY, "ImpactLoss")
ORGANISERS = os.path.join(THIRD_PARTY, "Learn2Reg26_PSMA")
BASELINE_DIR = os.path.join(ORGANISERS, "convexadam_psmareg_baseline")
SCORING_DIR = os.path.join(ORGANISERS, "psmareg_scoring_program")

INPUT_SHAPE = (192, 192, 288)          # PSMAReg volume grid
SPACING = (2.7344, 2.7344, 3.27)       # mm
