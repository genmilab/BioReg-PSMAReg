"""Training loss of the BioReg SITReg networks.

  L = w_sim * MIND-SSC(warped moving CT, fixed CT)
    + w_impact * IMPACT(warped moving CT, fixed CT)        (TotalSegmentator features)
    + w_dice * sparse organ Dice                           (K organ classes sampled per step)
    + w_reg * CT-stiffness-weighted diffusion              (bone stiffer than soft tissue)
    + w_volpres * L_vp                                     (mean |det J - 1| inside the lesion mask)
    + w_incomp * stiffness-weighted ||div u||^2            (incompressibility)
"""
import torch
from MIR.image_similarity.MIND_SSC import MIND_loss
from MIR.image_similarity.Dice import sparse_dice_from_int_labels, DiceLoss
from MIR.deformation_regularizer import Grad3d
from MIR.deformation_regularizer.LocalRegularizers import LocalGrad3d

from .paths import IMPACT_DIR


def _make_impact(model_name="TS/M258.pt"):
    import sys
    sys.path.insert(0, IMPACT_DIR)
    from IMPACT import IMPACTReg
    return IMPACTReg(model_name=model_name, shape=[96, 96, 96], in_channels=1, weights=[1, 1]).cuda()


def _divergence_sq(flow):
    """Squared divergence of the displacement field (first-order local volume-change rate).
    Penalizing it -> near-incompressible field -> preserves lesion volume (MTV/TLG). (B,H-1,W-1,D-1)."""
    ux, uy, uz = flow[:, 0], flow[:, 1], flow[:, 2]
    dux = ux[:, 1:, :-1, :-1] - ux[:, :-1, :-1, :-1]
    duy = uy[:, :-1, 1:, :-1] - uy[:, :-1, :-1, :-1]
    duz = uz[:, :-1, :-1, 1:] - uz[:, :-1, :-1, :-1]
    return (dux + duy + duz) ** 2


def _jacobian_det(flow):
    """Determinant of the Jacobian of phi(x)=x+u, per voxel on the interior. det=1 -> volume preserved,
    det<1 shrink, det>1 grow. Exact local volume measure (better than divergence for larger deformations).
    Returns (B, H-1, W-1, D-1)."""
    d0, d1, d2 = flow[:, 0], flow[:, 1], flow[:, 2]

    def gx(a):  # d/dx (axis H)
        return a[:, 1:, :-1, :-1] - a[:, :-1, :-1, :-1]

    def gy(a):  # d/dy (axis W)
        return a[:, :-1, 1:, :-1] - a[:, :-1, :-1, :-1]

    def gz(a):  # d/dz (axis D)
        return a[:, :-1, :-1, 1:] - a[:, :-1, :-1, :-1]

    J00, J01, J02 = 1 + gx(d0), gy(d0), gz(d0)
    J10, J11, J12 = gx(d1), 1 + gy(d1), gz(d1)
    J20, J21, J22 = gx(d2), gy(d2), 1 + gz(d2)
    return (J00 * (J11 * J22 - J12 * J21)
            - J01 * (J10 * J22 - J12 * J20)
            + J02 * (J10 * J21 - J11 * J20))


class PSMARegLoss:
    def __init__(self, num_classes=118, w_sim=1.0, w_dice=1.0, w_reg=1.0, dice_K=14,
                 use_stiffness=True, w_impact=0.0, impact_model="TS/M258.pt",
                 w_incomp=0.0, w_volpres=0.0):
        self.w_sim, self.w_dice, self.w_reg = w_sim, w_dice, w_reg
        self.w_impact, self.w_incomp, self.w_volpres = w_impact, w_incomp, w_volpres
        self.num_classes, self.dice_K, self.use_stiffness = num_classes, dice_K, use_stiffness
        self.mind = MIND_loss()
        self.dice = DiceLoss(one_hot=False)
        self.local_grad = LocalGrad3d(penalty="l2")
        self.grad = Grad3d(penalty="l2")
        self.impact = _make_impact(impact_model) if w_impact > 0 else None

    def __call__(self, warped_ct, fixed_ct, flow, warp_fn,
                 moving_lab=None, fixed_lab=None, stiff=None, lesion_mask=None):
        """warp_fn(tensor, flow) warps a (B, K, ...) tensor (SpatialTransformer).
        warped_ct / fixed_ct are window-normalised to [0, 1]; IMPACT receives HU values."""
        zero = torch.zeros((), device=warped_ct.device)
        sim = self.mind(warped_ct, fixed_ct)

        impact = zero
        if self.impact is not None:
            hu_w = warped_ct * 600.0 - 300.0   # invert [-300, 300] -> [0, 1]
            hu_f = fixed_ct * 600.0 - 300.0
            impact = self.impact(hu_w, hu_f).squeeze()

        reg = self.local_grad(flow, stiff) if self.use_stiffness and stiff is not None else self.grad(flow)

        dice = zero
        if moving_lab is not None and fixed_lab is not None and self.w_dice > 0:
            dice = sparse_dice_from_int_labels(
                moving_lab, fixed_lab, flow, warp_fn,
                num_classes=self.num_classes, K=self.dice_K,
                include_bg=False, present_only=True, dice_loss=self.dice,
            )

        incomp = zero
        if self.w_incomp > 0:
            dsq = _divergence_sq(flow)
            incomp = (dsq * stiff[:, 0, :-1, :-1, :-1]).mean() if stiff is not None else dsq.mean()

        volpres = zero
        if self.w_volpres > 0 and lesion_mask is not None:
            # L_vp: |det J - 1| only inside the dilated PET-lesion mask, so lesions keep their
            # volume while healthy tissue deforms freely
            jdet = _jacobian_det(flow)                         # (B, H-1, W-1, D-1)
            lm = lesion_mask[:, 0, :-1, :-1, :-1]
            volpres = ((jdet - 1.0).abs() * lm).sum() / lm.sum().clamp(min=1.0)

        total = (self.w_sim * sim + self.w_dice * dice + self.w_reg * reg
                 + self.w_impact * impact + self.w_incomp * incomp + self.w_volpres * volpres)
        return total, {"sim": float(sim), "dice": float(dice), "reg": float(reg),
                       "impact": float(impact), "incomp": float(incomp), "volpres": float(volpres)}
