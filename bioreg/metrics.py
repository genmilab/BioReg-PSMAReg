"""Official PSMAReg metrics for the held-out training pairs.

Re-implements the scoring path of the organisers' scoring program (psmareg_scoring_program/
scoring.py, fetched by setup.sh) for training subjects, which have all labels: the stored
half-resolution field (3, 96, 96, 144) is upsampled x2 trilinearly with no value rescaling, the
moving CT and PET labels are warped (nearest), and CT Dice, HD95, MTV and TLG errors and %NDV are
computed with the organisers' surface-distance and Jacobian code.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .paths import SCORING_DIR

sys.path.insert(0, SCORING_DIR)
import digital_diffeomorphism as dd                      # noqa: E402  (organisers' code)
from surface_distance import metrics as surface_metrics  # noqa: E402  (organisers' code)


class ScorerST(torch.nn.Module):
    """Nearest-mode SpatialTransformer identical to scoring.py's."""
    def __init__(self, size, mode="nearest"):
        super().__init__()
        self.mode = mode
        vectors = [torch.arange(0, s) for s in size]
        grid = torch.stack(torch.meshgrid(vectors, indexing="ij")).unsqueeze(0).float()
        self.register_buffer("grid", grid)

    def forward(self, src, flow):
        new_locs = self.grid + flow
        shape = flow.shape[2:]
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
        new_locs = new_locs.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
        return F.grid_sample(src, new_locs, align_corners=False, mode=self.mode)


def average_ct_dice(fixed_labels, warped_labels, label_ids=range(1, 118)):
    s = []
    for l in label_ids:
        d = surface_metrics.compute_dice_coefficient(fixed_labels == l, warped_labels == l)
        if not np.isnan(d):
            s.append(float(d))
    return float(np.mean(s)) if s else float("nan")


def average_ct_hd95(fixed_labels, moving_labels, warped_labels, spacing, label_ids=range(1, 118)):
    s = []
    for l in label_ids:
        fm = fixed_labels == l; mm = moving_labels == l
        if not fm.any() or not mm.any():
            continue
        sd = surface_metrics.compute_surface_distances(fm, warped_labels == l, spacing)
        h = surface_metrics.compute_robust_hausdorff(sd, 95.0)
        if np.isfinite(h):
            s.append(float(h))
    return float(np.mean(s)) if s else float("nan")


def score_disp_low(disp_low, ct_lbls_fx, ct_lbls_mv, pet_lbls_mv, pet_img_mv, ct_img_fx,
                   spacing, device="cuda", scorer_st=None, full_res=False):
    """disp_low: np (3,96,96,144) half-grid voxel disp (validation format, upsampled x2 like the
    official scorer), OR (3,192,192,288) full-res if full_res=True (TEST-phase Docker format).
    Returns dict of the 5 metrics."""
    if scorer_st is None:
        scorer_st = ScorerST((192, 192, 288)).to(device)
    d = torch.from_numpy(disp_low).float().to(device)
    if d.shape[0] != 3:
        d = d.permute(3, 0, 1, 2)
    with torch.inference_mode():
        if full_res:
            d = d.unsqueeze(0)                                    # already 192^3, no upsample
        else:
            d = F.interpolate(d.unsqueeze(0), scale_factor=2, mode="trilinear", align_corners=False)
        ct_mv = torch.from_numpy(ct_lbls_mv).float().to(device)[None, None]
        pet_mv = torch.from_numpy(pet_lbls_mv).float().to(device)[None, None]
        pet_im = torch.from_numpy(pet_img_mv).float().to(device)
        w_ct = scorer_st(ct_mv, d).squeeze()
        w_pet = scorer_st(pet_mv, d).squeeze()
        mtv_b = torch.count_nonzero(pet_mv > 0).item()
        mtv_a = torch.count_nonzero(w_pet > 0).item()
        tlg_b = torch.sum((pet_mv.squeeze() > 0).float() * pet_im).item()
        tlg_a = torch.sum((w_pet > 0).float() * pet_im).item()
    warped_ct = torch.round(w_ct).cpu().numpy()
    dsc = average_ct_dice(ct_lbls_fx, warped_ct)
    hd95 = average_ct_hd95(ct_lbls_fx, ct_lbls_mv, warped_ct, tuple(float(s) for s in spacing))
    mtv = 100 * abs(mtv_a - mtv_b) / max(mtv_b, 1e-6)
    tlg = 100 * abs(tlg_a - tlg_b) / max(tlg_b, 1e-6)
    disp_np = d.squeeze(0).cpu().numpy()
    mask = ct_img_fx[1:-1, 1:-1, 1:-1] > 0
    trans_ = disp_np + dd.get_identity_grid(disp_np)
    jac = dd.calc_jac_dets(trans_)
    _, _, ndv_vol, _ = dd.calc_measurements(jac, mask)
    ndv = ndv_vol / np.sum(mask) * 100
    return {"DSC": dsc, "HD95": hd95, "MTV": mtv, "TLG": tlg, "NDV": ndv}
