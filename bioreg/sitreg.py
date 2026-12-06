"""SITReg network for the PSMAReg grid (192, 192, 288) and its displacement output.
Configuration adapted from MIR's tutorials/IXI_SITReg/train_SITReg.py (Apache-2.0).
"""
import torch
from MIR.models import SpatialTransformer, EncoderFeatureExtractor, SITReg
from MIR.models.SITReg import ReLUFactory, GroupNormalizerFactory
from MIR.models.SITReg.composable_mapping import DataFormat
from MIR.models.SITReg.deformation_inversion_layer.fixed_point_iteration import (
    AndersonSolver, AndersonSolverArguments,
    MaxElementWiseAbsStopCriterion, RelativeL2ErrorStopCriterion,
)

INPUT_SHAPE = (192, 192, 288)


def mapping_to_flow(mapping, data_format=None):
    if data_format is None:
        data_format = DataFormat.voxel_displacements()
    return mapping.sample(data_format=data_format).generate_values()


def create_sitreg(input_shape=INPUT_SHAPE, device="cuda", anderson_iters=16, in_channels=1):
    feat = EncoderFeatureExtractor(
        n_input_channels=in_channels,
        activation_factory=ReLUFactory(),
        n_features_per_resolution=[12, 16, 32, 64, 128, 128],
        n_convolutions_per_resolution=[2, 2, 2, 2, 2, 2],
        input_shape=input_shape,
        normalizer_factory=GroupNormalizerFactory(2),
    ).to(device)
    fwd_solver = AndersonSolver(
        MaxElementWiseAbsStopCriterion(min_iterations=2, max_iterations=anderson_iters, threshold=1e-2),
        AndersonSolverArguments(memory_length=4),
    )
    bwd_solver = AndersonSolver(
        RelativeL2ErrorStopCriterion(min_iterations=2, max_iterations=anderson_iters, threshold=1e-2),
        AndersonSolverArguments(memory_length=4),
    )
    net = SITReg(
        feature_extractor=feat,
        n_transformation_convolutions_per_resolution=[2, 2, 2, 2, 2, 2],
        n_transformation_features_per_resolution=[12, 64, 128, 256, 256, 256],
        max_control_point_multiplier=0.99,
        affine_transformation_type=None,
        input_voxel_size=(1.0, 1.0, 1.0),
        input_shape=input_shape,
        transformation_downsampling_factor=(1.0, 1.0, 1.0),
        forward_fixed_point_solver=fwd_solver,
        backward_fixed_point_solver=bwd_solver,
        activation_factory=ReLUFactory(),
        normalizer_factory=GroupNormalizerFactory(4),
    ).to(device)
    return net


def forward_flow(model, moving, fixed):
    """Return voxel-displacement flow that warps `moving` into `fixed` space, (B,3,H,W,D)."""
    mp = model(moving, fixed, mappings_for_levels=((0, False),))[0]
    return mapping_to_flow(mp.forward_mapping)
