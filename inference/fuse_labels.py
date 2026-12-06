"""Weighted per-voxel vote of several organ label maps (CPU).

    python inference/fuse_labels.py <out_dir> <dirA>:<wA> <dirB>:<wB> ...

Each directory holds <id>_<tp>.nii label maps; the fused maps are written to <out_dir> with the
header of the first input. Background competes like any label. BioReg fuses SegResNet-xl (1.5),
SegResNet-big (1.0) and TotalSegmentator (1.0); list the strongest model first so that ties go to it.
"""
import os, sys, glob
import numpy as np
import nibabel as nib

def weighted_vote(preds, weights):
    # Fast N*N vote: fused label per voxel is one of the N models' predictions
    # there, so compare N*N (not 118*N). Pass preds strongest-weight-first so
    # argmax ties favor the strongest model.
    N = len(preds); shape = preds[0].shape
    votes = np.zeros((N,) + shape, np.float32)
    for i in range(N):
        for j in range(N):
            votes[i] += weights[j] * (preds[j] == preds[i])
    best_i = votes.argmax(0)
    stacked = np.stack(preds, 0)
    return np.take_along_axis(stacked, best_i[None], 0)[0].astype(np.uint8)

def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    specs = []
    for a in sys.argv[2:]:
        d, w = a.rsplit(":", 1)
        specs.append((d, float(w)))
    print("fusion inputs:", [(os.path.basename(d), w) for d, w in specs], flush=True)

    # union of cases across all dirs
    cases = set()
    for d, _ in specs:
        for f in glob.glob(os.path.join(d, "*.nii")) + glob.glob(os.path.join(d, "*.nii.gz")):
            cases.add(os.path.basename(f).split(".nii")[0])
    cases = sorted(cases)
    print(f"cases: {len(cases)}", flush=True)

    n = 0
    for c in cases:
        vols, ws, ref = [], [], None
        for d, w in specs:
            for ext in (".nii", ".nii.gz"):
                fp = os.path.join(d, c + ext)
                if os.path.exists(fp):
                    nii = nib.load(fp)
                    vols.append(nii.get_fdata().astype(np.uint8))
                    ws.append(w)
                    if ref is None:
                        ref = nii
                    break
        if not vols:
            continue
        fused = vols[0] if len(vols) == 1 else weighted_vote(vols, ws)
        nib.save(nib.Nifti1Image(fused, ref.affine, ref.header),
                 os.path.join(out, c + ".nii"))
        n += 1
        if n % 5 == 0:
            print(f"  fused {n}/{len(cases)}", flush=True)
    print(f"fused {n} label maps -> {out}", flush=True)

if __name__ == "__main__":
    main()
