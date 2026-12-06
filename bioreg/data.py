"""PSMAReg data: CT normalisation, CT stiffness map, pair enumeration, held-out split, datasets.

Longitudinal registration: fixed = baseline (00), moving = follow-up (01, 02, ...).
  - PrealignedDataset: rigidly pre-aligned pairs cached by train/prealign.py (used to fine-tune
    the BioReg ensemble members). With PSMA_LESION_MASK=1 it also returns the fixed manual
    PET-lesion mask dilated by 2 voxels, the mask m of the volume-preservation loss L_vp.
  - PairedCTDataset: baseline/follow-up CT pairs with organ labels (no pre-alignment).
  - UnpairedSynthDataset: single CT + random smooth synthetic deformation (pre-training).
All volumes are (192, 192, 288); CT is window-normalised [-300, 300] HU -> [0, 1]. A per-voxel
CT stiffness map (bone stiff, soft tissue flexible) weights the diffusion regulariser.
"""
import json
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

CT_WINDOW = (-300.0, 300.0)
INPUT_SHAPE = (192, 192, 288)


def ct_window_normalize(vol, window=CT_WINDOW):
    lo, hi = window
    v = np.clip(vol, lo, hi)
    return ((v - lo) / (hi - lo)).astype(np.float32)


MAX_STIFF = float(os.environ.get("PSMA_MAX_STIFF", "5.0"))


def ct_stiffness_map(raw_hu, bone_center=200.0, bone_width=40.0, max_stiff=None):
    """Per-voxel regularization weight from raw CT HU: bone (high HU) -> stiff.
    Returns float32 in [1, max_stiff]. max_stiff defaults to $PSMA_MAX_STIFF (5.0);
    lowering it lets ribs/vertebrae deform, which they genuinely do between timepoints."""
    if max_stiff is None:
        max_stiff = MAX_STIFF
    bone = 1.0 / (1.0 + np.exp(-(raw_hu - bone_center) / bone_width))  # sigmoid, ~1 at bone
    return (1.0 + (max_stiff - 1.0) * bone).astype(np.float32)


def add_lesion_stiffness(stiff, pet_lesion_label, lesion_stiff=10.0, dilate=2):
    """Optional (PSMA_PET_STIFF): raise the regularisation weight to `lesion_stiff` inside the
    dilated PET lesions so the field is near-rigid there. Arrays are float32 on the fixed grid."""
    m = (pet_lesion_label > 0).astype(np.float32)
    if m.sum() > 0 and dilate > 0:
        from scipy.ndimage import binary_dilation
        m = binary_dilation(m > 0, iterations=dilate).astype(np.float32)
    return np.maximum(stiff, lesion_stiff * m).astype(np.float32)


def _load(path):
    import nibabel as nib
    return nib.load(path)


def resolve(ref_dir, rel):
    return os.path.join(ref_dir, rel.lstrip("./")) if rel.startswith("./") else os.path.join(ref_dir, rel)


def enumerate_paired(dataset_json, split_key):
    """Return list of dicts: baseline<->each follow-up pairing with resolved rel paths.
    Keys: fixed_ct, moving_ct, fixed_lab, moving_lab (labels may be None for val)."""
    with open(dataset_json) as f:
        d = json.load(f)
    pairs = []
    for e in d.get(split_key, []):
        base_ct = e.get("Baseline CT") or e.get("CT")
        base_lab = e.get("Baseline CT Label") or e.get("CT Label")
        # find all follow-up indices present
        k = 1
        while True:
            key = f"Follow-up {k:02d} CT"
            if key not in e:
                break
            pairs.append({
                "subject": e["subject"],
                "fixed_ct": base_ct,
                "moving_ct": e[key],
                "fixed_lab": base_lab,
                "moving_lab": e.get(f"Follow-up {k:02d} CT Label"),
                "fixed_pet": e.get("Baseline PET") or e.get("PET"),
                "moving_pet": e.get(f"Follow-up {k:02d} PET"),
            })
            k += 1
    return pairs


def enumerate_singles(dataset_json, split_keys):
    """All individual CT scans (baseline + follow-ups) with organ labels, for synth pretraining."""
    with open(dataset_json) as f:
        d = json.load(f)
    singles = []
    for sk in split_keys:
        for e in d.get(sk, []):
            base_ct = e.get("Baseline CT") or e.get("CT")
            base_lab = e.get("Baseline CT Label") or e.get("CT Label")
            if base_ct and base_lab:
                singles.append({"subject": e["subject"], "ct": base_ct, "lab": base_lab})
            k = 1
            while True:
                key = f"Follow-up {k:02d} CT"
                if key not in e:
                    break
                lab = e.get(f"Follow-up {k:02d} CT Label")
                if lab:
                    singles.append({"subject": e["subject"], "ct": e[key], "lab": lab})
                k += 1
    return singles


class PairedCTDataset(Dataset):
    """Real baseline<->follow-up CT pairs. Returns tensors shaped (1,H,W,D)."""

    def __init__(self, ref_dir, dataset_json, split_key="training_paired", with_labels=True,
                 subjects=None):
        self.ref_dir = ref_dir
        self.pairs = enumerate_paired(dataset_json, split_key)
        if subjects is not None:
            subjects = set(subjects)
            self.pairs = [p for p in self.pairs if p["subject"] in subjects]
        self.with_labels = with_labels

    def __len__(self):
        return len(self.pairs)

    def _load_ct(self, rel):
        raw = _load(resolve(self.ref_dir, rel)).get_fdata().astype(np.float32)
        return ct_window_normalize(raw), raw

    def __getitem__(self, i):
        p = self.pairs[i]
        fct, fraw = self._load_ct(p["fixed_ct"])
        mct, mraw = self._load_ct(p["moving_ct"])
        fixed_img = torch.from_numpy(fct)[None]; moving_img = torch.from_numpy(mct)[None]
        out = {
            "subject": p["subject"],
            "fixed_ct": fixed_img,
            "moving_ct": moving_img,
            "fixed_stiff": torch.from_numpy(ct_stiffness_map(fraw))[None],
        }
        if self.with_labels and p["fixed_lab"] and p["moving_lab"]:
            fl = _load(resolve(self.ref_dir, p["fixed_lab"])).get_fdata().astype(np.int16)
            ml = _load(resolve(self.ref_dir, p["moving_lab"])).get_fdata().astype(np.int16)
            out["fixed_lab"] = torch.from_numpy(fl.astype(np.int64))[None]
            out["moving_lab"] = torch.from_numpy(ml.astype(np.int64))[None]
            out["has_lab"] = True
        else:
            out["has_lab"] = False
        return out


class PrealignedDataset(Dataset):
    """Rigidly pre-aligned pairs from the train/prealign.py cache (npz).
    Used to fine-tune SITReg as a residual model for the rigid -> SITReg cascade.
    Environment switches:
      PSMA_LESION_MASK=1  return the fixed PET-lesion mask (dilated by 2 voxels) for L_vp;
      PSMA_PET_STIFF=s    optional: raise the regularisation weight to s inside that mask (off by default)."""

    def __init__(self, ref_dir, cache_dir, subjects=None, aug_shift=0, aug_intensity=False,
                 aug_seed=0):
        import glob as _glob
        self.ref_dir = ref_dir
        self.files = sorted(_glob.glob(os.path.join(cache_dir, "*.npz")))
        if subjects is not None:
            subs = set(subjects)
            self.files = [f for f in self.files
                          if os.path.basename(f).split("__")[0] in subs]
        # aug_shift: max random rigid voxel jitter applied consistently to moving CT+labels.
        # Teaches the residual model to recover when the ANTs affine stage under-corrects
        # (the measured failure mode: large z / FOV offsets).
        self.aug_shift = int(aug_shift)
        self.aug_intensity = bool(aug_intensity)
        self.aug_seed = aug_seed
        self.pet_stiff = float(os.environ.get("PSMA_PET_STIFF", "0"))  # >0: rigidify field at PET lesions
        self.lesion_mask_out = os.environ.get("PSMA_LESION_MASK", "0") == "1"  # emit soft lesion mask

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i], allow_pickle=True)
        subject = os.path.basename(self.files[i]).split("__")[0]
        fraw = _load(resolve(self.ref_dir, str(d["fixed_ct_rel"]))).get_fdata().astype(np.float32)
        mct = d["moving_ct"].astype(np.float32)
        mlab = d["moving_lab"]
        flab_rel = str(d["fixed_lab_rel"])
        has_lab = bool(flab_rel) and mlab.size > 0
        if has_lab:
            mlab = mlab.astype(np.int64)

        if self.aug_shift or self.aug_intensity:
            rng = np.random.default_rng(self.aug_seed * 1000003 + i + int(np.random.randint(1 << 30)))
            if self.aug_shift:
                # rigid translation only -> correspondence stays exact for CT and labels
                s = self.aug_shift
                sh = (int(rng.integers(-s // 2, s // 2 + 1)),
                      int(rng.integers(-s // 2, s // 2 + 1)),
                      int(rng.integers(-s, s + 1)))            # larger jitter along z
                mct = np.roll(mct, sh, axis=(0, 1, 2))
                if has_lab:
                    mlab = np.roll(mlab, sh, axis=(0, 1, 2))
            if self.aug_intensity:
                # moving_ct is window-normalized to [0,1]; jitter contrast/brightness/noise.
                # Targets the measured bimodal HU domain across this dataset.
                g = float(rng.uniform(0.8, 1.25))
                mct = np.clip(mct, 0.0, 1.0) ** g
                mct = mct * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.05, 0.05))
                mct = mct + rng.normal(0.0, 0.01, size=mct.shape).astype(np.float32)
                mct = np.clip(mct, 0.0, 1.0).astype(np.float32)

        fixed_ct = torch.from_numpy(ct_window_normalize(fraw))[None]
        moving_ct = torch.from_numpy(np.ascontiguousarray(mct))[None]
        stiff = ct_stiffness_map(fraw)
        lesion_mask = None
        if self.pet_stiff > 0 or self.lesion_mask_out:
            # derive fixed PET lesion label: imagesTr/..._0000_00 -> labelsTr/..._0001_00
            fpet_lab_rel = (str(d["fixed_ct_rel"]).replace("imagesTr", "labelsTr")
                            .replace("_0000_", "_0001_"))
            try:
                plab = _load(resolve(self.ref_dir, fpet_lab_rel)).get_fdata().astype(np.float32)
                if self.pet_stiff > 0:
                    stiff = add_lesion_stiffness(stiff, plab, lesion_stiff=self.pet_stiff)
                if self.lesion_mask_out:
                    m = (plab > 0).astype(np.float32)
                    if m.sum() > 0:
                        from scipy.ndimage import binary_dilation
                        m = binary_dilation(m > 0, iterations=2).astype(np.float32)
                    lesion_mask = m
            except Exception:
                pass
        out = {
            "subject": subject,
            "fixed_ct": fixed_ct,
            "moving_ct": moving_ct,
            "fixed_stiff": torch.from_numpy(stiff)[None],
        }
        if lesion_mask is not None:
            out["lesion_mask"] = torch.from_numpy(lesion_mask)[None]
        if has_lab:
            fl = _load(resolve(self.ref_dir, flab_rel)).get_fdata().astype(np.int64)
            out["fixed_lab"] = torch.from_numpy(fl)[None]
            out["moving_lab"] = torch.from_numpy(np.ascontiguousarray(mlab))[None]
            out["has_lab"] = True
        else:
            out["has_lab"] = False
        return out


def random_smooth_flow(shape, max_disp=12.0, ctrl=(6, 6, 9), device="cpu", generator=None):
    """Random low-frequency displacement field (1,3,H,W,D) in full-res voxel units."""
    low = torch.randn(1, 3, *ctrl, device=device, generator=generator)
    flow = F.interpolate(low, size=shape, mode="trilinear", align_corners=False)
    # normalize each sample to a target max displacement
    m = flow.abs().amax()
    if float(m) > 0:
        flow = flow / m * max_disp
    return flow


class UnpairedSynthDataset(Dataset):
    """Single CT + random synthetic deformation -> (fixed=original, moving=warped).
    Provides warped organ label as supervised signal (labels are consistent by construction)."""

    def __init__(self, ref_dir, dataset_json, split_keys=("training_unpaired", "training_paired"),
                 max_disp=12.0, seed=0):
        self.ref_dir = ref_dir
        self.singles = enumerate_singles(dataset_json, split_keys)
        self.max_disp = max_disp
        self.seed = seed
        from MIR.models.registration_utils import SpatialTransformer
        self._ST = SpatialTransformer(INPUT_SHAPE, mode="bilinear")
        self._STnn = SpatialTransformer(INPUT_SHAPE, mode="nearest")

    def __len__(self):
        return len(self.singles)

    def __getitem__(self, i):
        s = self.singles[i]
        raw = _load(resolve(self.ref_dir, s["ct"])).get_fdata().astype(np.float32)
        ct = torch.from_numpy(ct_window_normalize(raw))[None][None]  # (1,1,H,W,D)
        lab = torch.from_numpy(_load(resolve(self.ref_dir, s["lab"])).get_fdata().astype(np.int64))[None][None]
        g = torch.Generator().manual_seed(self.seed * 100003 + i)
        flow = random_smooth_flow(INPUT_SHAPE, self.max_disp, generator=g)
        with torch.no_grad():
            moving = self._ST(ct, flow).clamp_(0, 1)
            moving_lab = self._STnn(lab.float(), flow).long()
        return {
            "subject": s["subject"],
            "fixed_ct": ct[0],           # (1,H,W,D)
            "moving_ct": moving[0],
            "fixed_lab": lab[0].long(),  # (1,H,W,D)
            "moving_lab": moving_lab[0],
            "fixed_stiff": torch.from_numpy(ct_stiffness_map(raw))[None],
            "has_lab": True,
        }


def subject_split(dataset_json, val_n=16, seed=0):
    """Deterministic subject-level split of the paired training subjects into (train, held-out).
    BioReg holds out 16 subjects; results are reported on 15 of them (0359 excluded)."""
    pairs = enumerate_paired(dataset_json, "training_paired")
    subs = sorted({p["subject"] for p in pairs})
    rng = random.Random(seed)
    rng.shuffle(subs)
    return set(subs[val_n:]), set(subs[:val_n])
