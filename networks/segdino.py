import torch.nn as nn
import torch.nn.functional as F

from networks.comparison_common import (
    DualBranchHeads3D,
    ModalConcatFusion3D,
    MultiModalEncoder3D,
    ResidualBlock3D,
    ScaleAwareDecoder3D,
    resolve_modality_mask,
)


class TokenPyramidAdapter3D(nn.Module):
    """3D adaptation of SegDINO's token pyramid idea for volumetric comparison."""

    def __init__(self, channels):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv3d(c, c, kernel_size=1) for c in channels])
        self.top_down_proj = nn.ModuleList(
            [
                nn.Identity(),
                nn.Conv3d(channels[1], channels[0], kernel_size=1),
                nn.Conv3d(channels[2], channels[1], kernel_size=1),
                nn.Conv3d(channels[3], channels[2], kernel_size=1),
            ]
        )
        self.scale_gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool3d(1),
                    nn.Conv3d(c, max(c // 4, 4), kernel_size=1),
                    nn.GELU(),
                    nn.Conv3d(max(c // 4, 4), c, kernel_size=1),
                    nn.Sigmoid(),
                )
                for c in channels
            ]
        )
        self.refine = nn.ModuleList([ResidualBlock3D(c) for c in channels])

    def forward(self, features):
        adapted = []
        top_context = None
        for idx in reversed(range(len(features))):
            feat = self.lateral[idx](features[idx])
            if top_context is not None:
                top = self.top_down_proj[idx + 1](top_context)
                feat = feat + F.interpolate(
                    top, size=feat.shape[2:], mode="trilinear", align_corners=False
                )
            feat = feat * self.scale_gates[idx](feat)
            feat = self.refine[idx](feat)
            adapted.insert(0, feat)
            top_context = feat
        return adapted


class SegDINO3DComparison(nn.Module):
    """3D multimodal SegDINO-style model for NPC segmentation comparison."""

    def __init__(
        self,
        in_modalities=4,
        base_channels=24,
        modality_dropout_probability=0.7,
        fusion_factory=ModalConcatFusion3D,
    ):
        super().__init__()
        if not 0.0 <= modality_dropout_probability <= 1.0:
            raise ValueError("modality_dropout_probability must be in [0, 1]")
        self.in_modalities = in_modalities
        self.modality_dropout_probability = modality_dropout_probability
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        self.encoder = MultiModalEncoder3D(
            in_modalities, channels, block_factory=ResidualBlock3D
        )
        self.fuse_oar = nn.ModuleList(
            [
                fusion_factory(c, num_modalities=in_modalities, block_factory=ResidualBlock3D)
                for c in channels
            ]
        )
        self.fuse_tumor = nn.ModuleList(
            [
                fusion_factory(c, num_modalities=in_modalities, block_factory=ResidualBlock3D)
                for c in channels
            ]
        )
        self.oar_tpa = TokenPyramidAdapter3D(channels)
        self.tumor_tpa = TokenPyramidAdapter3D(channels)
        self.oar_decoder = ScaleAwareDecoder3D(channels)
        self.tumor_decoder = ScaleAwareDecoder3D(channels)
        self.heads = DualBranchHeads3D(channels[0])

    def forward(self, x, modality_mask=None):
        modality_mask = resolve_modality_mask(
            x,
            self.in_modalities,
            self.training,
            self.modality_dropout_probability,
            modality_mask,
        )
        self.last_modality_mask = modality_mask.detach()
        features_by_scale = self.encoder(x, modality_mask)
        oar_features = [
            self.fuse_oar[idx](features_by_scale[idx], modality_mask) for idx in range(4)
        ]
        tumor_features = [
            self.fuse_tumor[idx](features_by_scale[idx], modality_mask) for idx in range(4)
        ]
        oar_feat = self.oar_decoder(self.oar_tpa(oar_features))
        tumor_feat = self.tumor_decoder(self.tumor_tpa(tumor_features))
        return self.heads(oar_feat, tumor_feat)
