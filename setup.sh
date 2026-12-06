#!/usr/bin/env bash
# Fetch the third-party code BioReg uses into third_party/, pinned to the exact commits used for
# the paper. It is imported from these folders rather than pip-installed.
#   MIR               SITReg, ConvexAdam (label mode), SpatialTransformer, losses
#   ImpactLoss        IMPACT semantic loss used to train the SITReg networks
#   Learn2Reg26_PSMA  organisers' baseline (ANTs preprocessing and rigid step) and scoring code
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party

fetch() {  # name url commit
  local name=$1 url=$2 commit=$3 dir="third_party/$1"
  if [ ! -d "$dir/.git" ]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
  fi
  git -C "$dir" fetch -q --depth 1 origin "$commit"
  git -C "$dir" checkout -q "$commit"
  echo "[ok] $name @ ${commit:0:7}"
}

fetch MIR              https://github.com/junyuchen245/MIR.git                01c3618868d39a7851285e1ce27056c37af80e2a
fetch ImpactLoss       https://github.com/vboussot/ImpactLoss.git            c62229ad4664dec906beb5aef6f773003b6d9133
fetch Learn2Reg26_PSMA https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA.git 0e10e966cb422ca4d8c4bbfc3ee22ac588e15e4f
