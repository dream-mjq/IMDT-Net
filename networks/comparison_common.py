import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_modality_mask(x, in_modalities, training, dropout_probability, modality_mask):
    batch_size = x.shape[0]
    if modality_mask is not None:
        modality_mask = torch.as_tensor(modality_mask, device=x.device, dtype=x.dtype)
        if modality_mask.ndim == 1:
            modality_mask = modality_mask.unsqueeze(0).expand(batch_size, -1)
        if modality_mask.shape != (batch_size, in_modalities):
            raise ValueError(
                "modality_mask must have shape ({}, {}) or ({},)".format(
                    batch_size, in_modalities, in_modalities
                )
            )
        return modality_mask.clamp(0.0, 1.0)

    modality_mask = x.new_ones((batch_size, in_modalities))
    if training and dropout_probability > 0.0 and in_modalities > 1:
        for batch_index in range(batch_size):
            if torch.rand((), device=x.device) < dropout_probability:
                num_drop = int(torch.randint(1, in_modalities, (), device=x.device).item())
                drop_indices = torch.randperm(in_modalities - 1, device=x.device)[:num_drop] + 1
                modality_mask[batch_index, drop_indices] = 0.0
    return modality_mask


def _num_groups(channels):
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ConvNormAct3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvNormAct3D(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(channels), channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.conv2(self.conv1(x)))


class DownBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, block_factory=ResidualBlock3D):
        super().__init__()
        self.down = ConvNormAct3D(in_channels, out_channels, stride=2)
        self.block = block_factory(out_channels)

    def forward(self, x):
        return self.block(self.down(x))


class UpBlock3D(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.proj = ConvNormAct3D(in_channels + skip_channels, out_channels)
        self.block = ResidualBlock3D(out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(self.proj(x))


class DualBranchHeads3D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.head_oar = nn.Conv3d(in_channels, 20, kernel_size=1)
        self.head_gtvn = nn.Conv3d(in_channels, 2, kernel_size=1)
        self.head_gtvp = nn.Conv3d(in_channels, 2, kernel_size=1)
        self.head_ctv63 = nn.Conv3d(in_channels, 2, kernel_size=1)
        self.head_ctv70 = nn.Conv3d(in_channels, 2, kernel_size=1)

    def forward(self, oar_feat, tumor_feat):
        return (
            self.head_oar(oar_feat),
            self.head_gtvn(tumor_feat),
            self.head_gtvp(tumor_feat),
            self.head_ctv63(tumor_feat),
            self.head_ctv70(tumor_feat),
        )


class ModalityEncoder3D(nn.Module):
    def __init__(self, channels, block_factory=ResidualBlock3D):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.stem = nn.Sequential(ConvNormAct3D(1, c1), block_factory(c1))
        self.down1 = DownBlock3D(c1, c2, block_factory=block_factory)
        self.down2 = DownBlock3D(c2, c3, block_factory=block_factory)
        self.down3 = DownBlock3D(c3, c4, block_factory=block_factory)

    def forward(self, x):
        f1 = self.stem(x)
        f2 = self.down1(f1)
        f3 = self.down2(f2)
        f4 = self.down3(f3)
        return [f1, f2, f3, f4]


class MultiModalEncoder3D(nn.Module):
    def __init__(self, in_modalities, channels, block_factory=ResidualBlock3D):
        super().__init__()
        self.in_modalities = in_modalities
        self.encoders = nn.ModuleList(
            [ModalityEncoder3D(channels, block_factory=block_factory) for _ in range(in_modalities)]
        )
        self.adapters = nn.ModuleList(
            [
                nn.ModuleList([ConvNormAct3D(c, c, kernel_size=1, padding=0) for c in channels])
                for _ in range(in_modalities)
            ]
        )

    def forward(self, x, modality_mask=None):
        if modality_mask is None:
            modality_mask = x.new_ones((x.shape[0], self.in_modalities))
        elif modality_mask.shape != (x.shape[0], self.in_modalities):
            raise ValueError(
                "modality_mask must have shape ({}, {})".format(x.shape[0], self.in_modalities)
            )
        modality_mask = modality_mask.to(device=x.device, dtype=x.dtype)
        x = x * modality_mask.view(x.shape[0], self.in_modalities, 1, 1, 1)
        inputs = torch.split(x, 1, dim=1)
        features_by_scale = [[] for _ in range(4)]
        for mod_idx in range(self.in_modalities):
            mod_features = self.encoders[mod_idx](inputs[mod_idx])
            for scale_idx, feat in enumerate(mod_features):
                feat = self.adapters[mod_idx][scale_idx](feat)
                feat = feat * modality_mask[:, mod_idx].view(-1, 1, 1, 1, 1)
                features_by_scale[scale_idx].append(feat)
        return features_by_scale


class ModalConcatFusion3D(nn.Module):
    def __init__(self, channels, num_modalities=4, block_factory=ResidualBlock3D):
        super().__init__()
        self.proj = ConvNormAct3D(channels * num_modalities, channels, kernel_size=1, padding=0)
        self.block = block_factory(channels)

    def forward(self, feature_list, modality_mask=None):
        return self.block(self.proj(torch.cat(feature_list, dim=1)))


class ScaleAwareDecoder3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.up3 = UpBlock3D(c4, c3, c3)
        self.up2 = UpBlock3D(c3, c2, c2)
        self.up1 = UpBlock3D(c2, c1, c1)
        self.refine = ResidualBlock3D(c1)

    def forward(self, features):
        f1, f2, f3, f4 = features
        x = self.up3(f4, f3)
        x = self.up2(x, f2)
        x = self.up1(x, f1)
        return self.refine(x)
