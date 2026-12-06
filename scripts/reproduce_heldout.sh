#!/usr/bin/env bash
# Reproduce the held-out BioReg results of the paper (Tables 1-3) from trained weights.
#
#   scripts/reproduce_heldout.sh <weights_dir>
#
# <weights_dir> holds the seven SITReg checkpoints (*.pth.tar) and seg_xl.pth / seg_big.pth.
# Needs one CUDA GPU and TotalSegmentator on PATH. Outputs go to outputs/ (BIOREG_OUTPUTS).
set -euo pipefail
cd "$(dirname "$0")/.."
W="$(cd "${1:?usage: scripts/reproduce_heldout.sh <weights_dir>}" && pwd)"
PY="${PYTHON:-python}"
D="${BIOREG_DATA:-data}"
O="${BIOREG_OUTPUTS:-outputs}"
MEMBERS="vp1_nh vp3_hr vp2_nh fulldice_hr_dsc s3_hr_incomp"

echo "== 1/6 held-out split"
$PY train/make_split.py

echo "== 2/6 rigid -> SITReg for the five members and the two single-network rows"
for m in $MEMBERS impact_hi hr; do
  $PY inference/sitreg_cascade.py --checkpoint "$W/sitreg_$m.pth.tar" --out-dir "$O/cascade_$m"
done

echo "== 3/6 weighted average of the five members"
$PY inference/ensemble.py "$O/ensemble" $(for m in $MEMBERS; do echo "$O/cascade_$m/predictions"; done) \
    --weights 0.30,0.24,0.18,0.14,0.14

echo "== 4/6 organ labels: SegResNet-xl, SegResNet-big and TotalSegmentator, fused by weighted vote"
$PY inference/segment.py --ckpt "$W/seg_xl.pth"  --init-filters 48 --out "$O/labels_segxl"
$PY inference/segment.py --ckpt "$W/seg_big.pth" --init-filters 32 --out "$O/labels_segbig"
mkdir -p "$O/labels_totalseg"
for f in "$O"/labels_segxl/*.nii; do
  b=$(basename "$f" .nii); sid=${b%_*}; tp=${b##*_}
  [ -f "$O/labels_totalseg/$b.nii" ] || \
    TotalSegmentator -i "$D/imagesTr/PSMARegPSMA_${sid}_0000_${tp}.nii.gz" -o "$O/labels_totalseg/$b" --ml -ta total
done
$PY inference/fuse_labels.py "$O/labels_fused" "$O/labels_segxl:1.5" "$O/labels_segbig:1.0" "$O/labels_totalseg:1.0"

echo "== 5/6 label-driven refinement, without and with lesion freezing"
REFINE=(--labels "$O/labels_fused" --lambda-w 0.75 --grid-sp 6 --disp-hw 5 --niter 150 --smooth 0 --exclude 0359)
$PY inference/refine.py "$O/ensemble" "$O/refine_no_freezing" "${REFINE[@]}"
$PY inference/refine.py "$O/ensemble" "$O/bioreg" "${REFINE[@]}" \
    --lesion-damp 1.0 --lesion-src pet --pet-thresh 10 --lesion-dilate 3

echo "== 6/6 scores on the 15 held-out pairs (0359 excluded)"
$PY evaluate/score.py --json "$O/scores.json" \
    sitreg_single="$O/cascade_impact_hi/predictions" sitreg_resolution_matched="$O/cascade_hr/predictions" \
    $(for m in $MEMBERS; do echo "member_$m=$O/cascade_$m/predictions"; done) \
    ensemble="$O/ensemble" refinement_no_freezing="$O/refine_no_freezing" bioreg="$O/bioreg"
