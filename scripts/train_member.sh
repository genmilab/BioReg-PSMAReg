#!/usr/bin/env bash
# Fine-tune one SITReg ensemble member on the rigidly pre-aligned training pairs, then run it on
# the held-out pairs and score it.
#
#   scripts/train_member.sh <tag> "<extra train/train_sitreg.py arguments>"
#   scripts/train_member.sh vp1_nh "--w-volpres 2.0 --resume <weights>/sitreg_impact_hi.pth.tar"
#
# Shared settings: MIND-SSC + IMPACT (0.6) + organ Dice (2.5, 40 classes per step) + CT-stiffness
# diffusion, 8 epochs, lr 4e-5, fixed PET-lesion mask for L_vp (PSMA_LESION_MASK=1).
# Run train/make_split.py and train/prealign.py first.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:?usage: scripts/train_member.sh <tag> \"<extra args>\"}"
XARGS="${2:-}"
PY="${PYTHON:-python}"
O="${BIOREG_OUTPUTS:-outputs}"
mkdir -p "$O/sitreg_$TAG"
export PSMA_LESION_MASK=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# shellcheck disable=SC2086
$PY train/train_sitreg.py --prealigned --pre-epochs 0 --ft-epochs 8 --lr 4e-5 --w-sim 1.0 \
    --w-impact 0.6 --dice-K 40 --w-dice 2.5 --val-n 16 --workers 6 --out-dir "$O/sitreg_$TAG" $XARGS \
    2>&1 | tee "$O/sitreg_$TAG/train.log"

$PY inference/sitreg_cascade.py --checkpoint "$O/sitreg_$TAG/best.pth.tar" --out-dir "$O/cascade_$TAG"
$PY evaluate/score.py "$TAG=$O/cascade_$TAG/predictions"
