import torch.nn as nn


class MultiTaskOutputAdapter(nn.Module):
    """Add the five NPC segmentation heads expected by the train/test pipeline."""

    def __init__(self, backbone, feature_channels, organ_channels=20):
        super().__init__()
        self.backbone = backbone
        self.organ_head = nn.Conv3d(feature_channels, organ_channels, kernel_size=1)
        self.gtvn_head = nn.Conv3d(feature_channels, 2, kernel_size=1)
        self.gtvp_head = nn.Conv3d(feature_channels, 2, kernel_size=1)
        self.ctv63_head = nn.Conv3d(feature_channels, 2, kernel_size=1)
        self.ctv70_head = nn.Conv3d(feature_channels, 2, kernel_size=1)

    def forward(self, x):
        features = self.backbone(x)
        return (
            self.organ_head(features),
            self.gtvn_head(features),
            self.gtvp_head(features),
            self.ctv63_head(features),
            self.ctv70_head(features),
        )
