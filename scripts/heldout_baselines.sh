#!/usr/bin/env bash
# The two baseline rows of Table 1 on the held-out pairs, computed with the organisers' baseline
# code (third_party/Learn2Reg26_PSMA, fetched by setup.sh):
#   rigid_only           ANTs rigid transform, no deformable stage
#   convexadam_baseline  ANTs affine + MIND ConvexAdam, default settings
# Run train/make_split.py first.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
D="${BIOREG_DATA:-data}"
O="${BIOREG_OUTPUTS:-outputs}"
ED=third_party/Learn2Reg26_PSMA/convexadam_psmareg_baseline/estimate_displacements.py
COMMON=(--reference-dir "$D" --dataset-json "$O/holdout16.json" --mir-src third_party/MIR/src
        --downsample-factor 2 --dtype float32 --overwrite)

$PY "$ED" "${COMMON[@]}" --stage affine --ants-transform Rigid --output-dir "$O/rigid_only"
$PY "$ED" "${COMMON[@]}" --stage affine-convex --ants-transform Affine --output-dir "$O/convexadam_baseline"
$PY evaluate/score.py rigid_only="$O/rigid_only/predictions" convexadam_baseline="$O/convexadam_baseline/predictions"
