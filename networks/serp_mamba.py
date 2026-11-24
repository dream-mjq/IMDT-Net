import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.comparison_common import (
    DualBranchHeads3D,
    ModalConcatFusion3D,
    MultiModalEncoder3D,
    ResidualBlock3D,
    ScaleAwareDecoder3D,
    _num_groups,
    resolve_modality_mask,
)


class SerpentineScanMixer3D(nn.Module):
    """Snake-order depthwise sequence mixer used as a dependency-light SIA scan."""

    def __init__(self, channels, kernel_size=5, max_scan_tokens=32768):
        super().__init__()
        self.max_scan_tokens = max_scan_tokens
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.scan = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.proj = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.gate = nn.Sequential(nn.Conv3d(channels, channels, kernel_size=1), nn.Sigmoid())

    @staticmethod
    def _snake_flatten(x):
        x = x.clone()
        x[:, :, :, 1::2, :] = x[:, :, :, 1::2, :].flip(-1)
        return x.flatten(2)

    @staticmethod
    def _snake_unflatten(x, shape):
        b, c, d, h, w = shape
        x = x.view(b, c, d, h, w)
        x[:, :, :, 1::2, :] = x[:, :, :, 1::2, :].flip(-1)
        return x

    def forward(self, x):
        residual = x
        x_norm = self.norm(x)
        spatial_shape = x_norm.shape[2:]
        scan_input = x_norm
        num_tokens = spatial_shape[0] * spatial_shape[1] * spatial_shape[2]
        if num_tokens > self.max_scan_tokens:
            scale = (self.max_scan_tokens / float(num_tokens)) ** (1.0 / 3.0)
            scan_size = tuple(max(4, int(dim * scale)) for dim in spatial_shape)
            scan_input = F.interpolate(
                x_norm, size=scan_size, mode="trilinear", align_corners=False
            )
        seq = self._snake_flatten(scan_input)
        mixed = self.scan(seq)
        mixed = self._snake_unflatten(mixed, scan_input.shape)
        if mixed.shape[2:] != spatial_shape:
            mixed = F.interpolate(
                mixed, size=spatial_shape, mode="trilinear", align_corners=False
            )
        mixed = self.proj(mixed) * self.gate(x_norm)
        return residual + mixed


class AmbiguityDrivenDualRecalibration3D(nn.Module):
    """3D adaptation of Serp-Mamba's ambiguity-driven recalibration concept."""

    def __init__(self, channels):
        super().__init__()
        self.low = nn.Parameter(torch.tensor(-0.5))
        self.high = nn.Parameter(torch.tensor(0.5))
        self.scale = nn.Parameter(torch.tensor(5.0))
        hidden = max(channels // 4, 4)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(nn.Conv3d(2, 1, kernel_size=3, padding=1), nn.Sigmoid())

    def forward(self, x):
        centered = x - x.mean(dim=(2, 3, 4), keepdim=True)
        std = centered.std(dim=(2, 3, 4), keepdim=True) + 1e-6
        z = centered / std
        lo = torch.minimum(self.low, self.high)
        hi = torch.maximum(self.low, self.high)
        ambiguity = torch.sigmoid((z - lo) * self.scale) * torch.sigmoid(
            (hi - z) * self.scale
        )
        channel = self.channel_gate(x * (1.0 + ambiguity))
        spatial_input = torch.cat(
            [ambiguity.mean(dim=1, keepdim=True), x.mean(dim=1, keepdim=True)], dim=1
        )
        spatial = self.spatial_gate(spatial_input)
        return x * (1.0 + channel * spatial)


class SerpMambaBlock3D(nn.Module):
    def __init__(self, channels, use_scan=True):
        super().__init__()
        self.local = ResidualBlock3D(channels)
        self.sia = SerpentineScanMixer3D(channels) if use_scan else nn.Identity()
        self.addr = AmbiguityDrivenDualRecalibration3D(channels)
        self.ffn = nn.Sequential(
            nn.GroupNorm(_num_groups(channels), channels),
            nn.Conv3d(channels, channels * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(channels * 2, channels, kernel_size=1),
        )

    def forward(self, x):
        x = self.local(x)
        x = self.sia(x)
        x = self.addr(x)
        return x + self.ffn(x)


class LightSerpMambaBlock3D(SerpMambaBlock3D):
    def __init__(self, channels):
        super().__init__(channels, use_scan=False)


class SerpMamba3DComparison(nn.Module):
    """3D multimodal Serp-Mamba-style model for NPC segmentation comparison."""

    def __init__(
        self,
        in_modalities=4,
        base_channels=16,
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
            in_modalities, channels, block_factory=LightSerpMambaBlock3D
        )
        self.fuse_oar = nn.ModuleList(
            [
                fusion_factory(
                    c, num_modalities=in_modalities, block_factory=LightSerpMambaBlock3D
                )
                for c in channels
            ]
        )
        self.fuse_tumor = nn.ModuleList(
            [
                fusion_factory(
                    c, num_modalities=in_modalities, block_factory=LightSerpMambaBlock3D
                )
                for c in channels
            ]
        )
        self.oar_context = nn.ModuleList(
            [
                nn.Identity(),
                SerpMambaBlock3D(channels[1]),
                SerpMambaBlock3D(channels[2]),
                SerpMambaBlock3D(channels[3]),
            ]
        )
        self.tumor_context = nn.ModuleList(
            [
                nn.Identity(),
                SerpMambaBlock3D(channels[1]),
                SerpMambaBlock3D(channels[2]),
                SerpMambaBlock3D(channels[3]),
            ]
        )
        self.oar_decoder = ScaleAwareDecoder3D(channels)
        self.tumor_decoder = ScaleAwareDecoder3D(channels)
        self.oar_addr = AmbiguityDrivenDualRecalibration3D(channels[0])
        self.tumor_addr = AmbiguityDrivenDualRecalibration3D(channels[0])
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
            self.oar_context[idx](self.fuse_oar[idx](features_by_scale[idx], modality_mask))
            for idx in range(4)
        ]
        tumor_features = [
            self.tumor_context[idx](self.fuse_tumor[idx](features_by_scale[idx], modality_mask))
            for idx in range(4)
        ]
        oar_feat = self.oar_addr(self.oar_decoder(oar_features))
        tumor_feat = self.tumor_addr(self.tumor_decoder(tumor_features))
        return self.heads(oar_feat, tumor_feat)
