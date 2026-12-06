"""Rigid initialisation and field utilities, built on the organisers' baseline code
(third_party/Learn2Reg26_PSMA/convexadam_psmareg_baseline/estimate_displacements.py).

The scanner table is removed, CT is clipped to [-300, 300] HU and downsampled by two, and ANTsPy
estimates a rigid transform with Mattes mutual information. The transform is returned as a
full-resolution voxel displacement, moving -> fixed.
"""
import ants
import estimate_displacements as ED

from .paths import MIR_SRC, SPACING

ED.ensure_mir(MIR_SRC)

warp_volume = ED.warp_volume                          # warp a volume by a (3, H, W, D) voxel field
compose_fields = ED.compose_deform_after_affine        # (r, u) -> x + r(x) + u(x + r(x))


class _PreprocessArgs:
    no_remove_bed = False


def rigid_displacement(fixed_raw, moving_raw, transform="Rigid", factor=2):
    """ANTs rigid (or affine) transform of the moving CT onto the fixed CT, evaluated as a
    (192, 192, 288, 3) voxel displacement on the full-resolution grid."""
    a = _PreprocessArgs()
    fixed_lr = ED.make_lowres_ants_image(ED.preprocess_ct(fixed_raw, a), SPACING, factor, (-300, 300))
    moving_lr = ED.make_lowres_ants_image(ED.preprocess_ct(moving_raw, a), SPACING, factor, (-300, 300))
    tx = ants.registration(fixed=fixed_lr, moving=moving_lr, type_of_transform=transform,
                           aff_metric="mattes", verbose=False)
    aff = ants.read_transform(tx["fwdtransforms"][0])
    full_ref = ED.make_lowres_ants_image(ED.preprocess_ct(fixed_raw, a), SPACING, 1, (-300, 300))
    return ED.ants_affine_to_fullres_voxel_disp(aff, full_ref, SPACING)
