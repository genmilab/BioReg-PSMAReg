#!/usr/bin/env bash
# Assemble the Docker build context of the BioReg inference container.
#
#   docker/prepare_context.sh <weights_dir> [context_dir]
#
# <weights_dir> must contain the five ensemble members listed in inference/members.json and
# seg_xl.pth. Run ./setup.sh first (the image needs third_party/MIR and the organisers' baseline).
# Then:
#   docker build -t bioreg <context_dir>
#   docker run --gpus all --network=none -v <in>:/app/input:ro -v <out>:/app/output bioreg \
#     /app/input/fixed_ct.nii.gz /app/input/fixed_pet.nii.gz \
#     /app/input/moving_ct.nii.gz /app/input/moving_pet.nii.gz /app/output/disp.nii.gz
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="$(cd "${1:?usage: docker/prepare_context.sh <weights_dir> [context_dir]}" && pwd)"
CTX="${2:-$ROOT/docker/build}"
BASELINE=third_party/Learn2Reg26_PSMA/convexadam_psmareg_baseline

[ -d "$ROOT/third_party/MIR/src" ] && [ -f "$ROOT/$BASELINE/estimate_displacements.py" ] \
  || { echo "third-party code missing: run ./setup.sh"; exit 1; }
rm -rf "$CTX"
mkdir -p "$CTX/app/bioreg" "$CTX/app/inference" "$CTX/app/weights" "$CTX/app/$BASELINE"

cp "$ROOT/docker/Dockerfile" "$ROOT/docker/requirements.txt" "$CTX/"
cp "$ROOT"/bioreg/*.py "$CTX/app/bioreg/"
cp "$ROOT/inference/register_pair.py" "$ROOT/inference/members.json" "$CTX/app/inference/"
cp "$ROOT/$BASELINE/estimate_displacements.py" "$CTX/app/$BASELINE/"
rsync -a --exclude .git "$ROOT/third_party/MIR/" "$CTX/app/third_party/MIR/"

for f in $(python3 -c "import json;print(' '.join(m['file'] for m in json.load(open('$ROOT/inference/members.json'))))") seg_xl.pth; do
  [ -f "$W/$f" ] || { echo "missing weight file: $W/$f"; exit 1; }
  cp "$W/$f" "$CTX/app/weights/"
done
echo "Build context ready: $CTX"
echo "Next: docker build -t bioreg \"$CTX\""
