import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.in1 = nn.InstanceNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.in2 = nn.InstanceNorm3d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False), nn.InstanceNorm3d(out_channels))

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.conv1(x)
        out = self.in1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.in2(out)
        out += identity
        out = self.relu(out)
        return out

class UpBlock3D(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.resblock = ResBlock3D(out_channels * 2, out_channels)

    def forward(self, x, skip_connection):
        x_up = self.up(x)
        if x_up.shape[2:] != skip_connection.shape[2:]:
            x_up = F.interpolate(x_up, size=skip_connection.shape[2:], mode='trilinear', align_corners=False)
        x_cat = torch.cat((x_up, skip_connection), dim=1)
        out = self.resblock(x_cat)
        return out

class ConvBlock3D(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.in1 = nn.InstanceNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.in1(out)
        out = self.relu(out)
        return out

class Expert(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        hidden_dim = out_channels
        self.net = nn.Sequential(nn.Conv3d(in_channels, hidden_dim, kernel_size=1, bias=False), nn.ReLU(inplace=True), nn.Conv3d(hidden_dim, out_channels, kernel_size=1, bias=False))

    def forward(self, x):
        return self.net(x)

class Router(nn.Module):

    def __init__(self, in_channels, num_experts):
        super().__init__()
        self.route_linear = nn.Conv3d(in_channels, num_experts, kernel_size=1)

    def forward(self, x):
        logits = self.route_linear(x)
        return F.softmax(logits, dim=1)

class MultimodalMoE(nn.Module):

    def __init__(self, channels, num_experts=4, top_k=2, num_modalities=4):
        super().__init__()
        self.num_experts = num_experts
        self.num_modalities = num_modalities
        self.channels = channels
        concat_input_dim = channels * num_modalities + num_modalities
        self.router = Router(in_channels=concat_input_dim, num_experts=num_experts)
        self.experts = nn.ModuleList([Expert(in_channels=concat_input_dim, out_channels=channels) for _ in range(num_experts)])

    def forward(self, feature_list, modality_mask):
        """
        Args:
            feature_list: List of [B, C, D, H, W], 缺失模态为全0 tensor
            modality_mask: [B, 4] 0/1 mask
        """
        batch_size, _, D, H, W = feature_list[0].shape
        concat_feats = torch.cat(feature_list, dim=1)
        mask_spatial = modality_mask.view(batch_size, self.num_modalities, 1, 1, 1).expand(-1, -1, D, H, W)
        moe_input = torch.cat([concat_feats, mask_spatial], dim=1)
        router_probs = self.router(moe_input)
        expert_sum = torch.zeros_like(feature_list[0])
        for i, expert in enumerate(self.experts):
            weight = router_probs[:, i:i + 1, ...]
            expert_out = expert(moe_input)
            expert_sum = expert_sum + weight * expert_out
        return expert_sum

class UNet3D_Robust(nn.Module):

    def __init__(self, in_modalities=4, enable_robust_training=True):
        """
        Args:
            in_modalities: Number of input modalities: CT, T1, T1C, and T2.
            enable_robust_training: 
                - True: 训练时随机丢弃MRI，验证/测试时全开。
                - False: 训练/验证/测试默认都全开。
        """
        super(UNet3D_Robust, self).__init__()
        self.enable_robust_training = enable_robust_training
        self.encoders = nn.ModuleList([nn.ModuleList([ResBlock3D(1, 32), ResBlock3D(32, 64, stride=2), ResBlock3D(64, 128, stride=2), ResBlock3D(128, 256, stride=2)]) for _ in range(4)])
        self.adapters = nn.ModuleList([nn.ModuleList([ConvBlock3D(32, 32), ConvBlock3D(64, 64), ConvBlock3D(128, 128), ConvBlock3D(256, 256)]) for _ in range(4)])
        self.moe_oar_blocks = nn.ModuleList([MultimodalMoE(32, num_experts=4), MultimodalMoE(64, num_experts=4), MultimodalMoE(128, num_experts=4), MultimodalMoE(256, num_experts=4)])
        self.moe_tumor_blocks = nn.ModuleList([MultimodalMoE(32, num_experts=4), MultimodalMoE(64, num_experts=4), MultimodalMoE(128, num_experts=4), MultimodalMoE(256, num_experts=4)])
        self.dec_oar_up3 = UpBlock3D(256, 128)
        self.dec_oar_up2 = UpBlock3D(128, 64)
        self.dec_oar_up1 = UpBlock3D(64, 32)
        self.head_oar = nn.Sequential(ConvBlock3D(32, 32), nn.Conv3d(32, 20, kernel_size=1))
        self.dec_primary_up3 = UpBlock3D(256, 128)
        self.dec_primary_up2 = UpBlock3D(128, 64)
        self.dec_primary_up1 = UpBlock3D(64, 32)
        self.head_gtvp = nn.Sequential(ConvBlock3D(32, 32), nn.Conv3d(32, 2, kernel_size=1))
        self.head_ctv70 = nn.Sequential(ConvBlock3D(32, 32), nn.Conv3d(32, 2, kernel_size=1))
        self.dec_node_up3 = UpBlock3D(256, 128)
        self.dec_node_up2 = UpBlock3D(128, 64)
        self.dec_node_up1 = UpBlock3D(64, 32)
        self.head_gtvn = nn.Sequential(ConvBlock3D(32, 32), nn.Conv3d(32, 2, kernel_size=1))
        self.head_ctv63 = nn.Sequential(ConvBlock3D(32, 32), nn.Conv3d(32, 2, kernel_size=1))

    def get_mask_from_code(self, code, batch_size, device):
        """
        Maps integer 0-7 to [B, 4] mask.
        0: CT only
        1: CT+T1, 2: CT+T1C, 3: CT+T2
        4: CT+T1+T1C, 5: CT+T1+T2, 6: CT+T1C+T2
        7: Full
        """
        mask = torch.zeros((batch_size, 4), device=device)
        mask[:, 0] = 1.0
        if code == 0:
            pass
        elif code == 1:
            mask[:, 1] = 1.0
        elif code == 2:
            mask[:, 2] = 1.0
        elif code == 3:
            mask[:, 3] = 1.0
        elif code == 4:
            mask[:, [1, 2]] = 1.0
        elif code == 5:
            mask[:, [1, 3]] = 1.0
        elif code == 6:
            mask[:, [2, 3]] = 1.0
        elif code == 7:
            mask[:, [1, 2, 3]] = 1.0
        else:
            raise ValueError('modality_code must be between 0 and 7')
        return mask

    def forward(self, x, modality_code=None):
        """
        x: [B, 4, D, H, W]
        modality_code: int (0-7) or None.
        """
        batch_size = x.shape[0]
        device = x.device
        modality_mask = None
        if modality_code is not None:
            modality_mask = self.get_mask_from_code(modality_code, batch_size, device)
        elif self.training and self.enable_robust_training:
            modality_mask = torch.ones((batch_size, 4), device=device)
            for b in range(batch_size):
                if torch.rand(1).item() > 0.3:
                    num_drop = torch.randint(1, 4, (1,)).item()
                    drop_indices = torch.randperm(3)[:num_drop] + 1
                    modality_mask[b, drop_indices] = 0
        else:
            modality_mask = torch.ones((batch_size, 4), device=device)
        mask_view = modality_mask.view(batch_size, 4, 1, 1, 1)
        x_masked = x * mask_view
        inputs = torch.split(x_masked, 1, dim=1)
        skips_map = [[] for _ in range(4)]
        for mod_idx in range(4):
            curr = inputs[mod_idx]
            for layer_idx, enc_layer in enumerate(self.encoders[mod_idx]):
                curr = enc_layer(curr)
                feat = self.adapters[mod_idx][layer_idx](curr)
                skips_map[mod_idx].append(feat)
        fused_oar_skips = []
        fused_tumor_skips = []
        for s in range(4):
            feat_ct = skips_map[0][s]
            feat_t1 = skips_map[1][s]
            feat_t1c = skips_map[2][s]
            feat_t2 = skips_map[3][s]
            oar_inputs = [feat_ct, feat_t1.detach(), feat_t1c.detach(), feat_t2.detach()]
            f_oar = self.moe_oar_blocks[s](oar_inputs, modality_mask)
            tumor_inputs = [feat_ct.detach(), feat_t1, feat_t1c, feat_t2]
            f_tumor = self.moe_tumor_blocks[s](tumor_inputs, modality_mask)
            fused_oar_skips.append(f_oar)
            fused_tumor_skips.append(f_tumor)
        d_oar = self.dec_oar_up3(fused_oar_skips[3], fused_oar_skips[2])
        d_oar = self.dec_oar_up2(d_oar, fused_oar_skips[1])
        d_oar = self.dec_oar_up1(d_oar, fused_oar_skips[0])
        out_oar = self.head_oar(d_oar)
        d_prim = self.dec_primary_up3(fused_tumor_skips[3], fused_tumor_skips[2])
        d_prim = self.dec_primary_up2(d_prim, fused_tumor_skips[1])
        d_prim = self.dec_primary_up1(d_prim, fused_tumor_skips[0])
        out_gtvp = self.head_gtvp(d_prim)
        out_ctv70 = self.head_ctv70(d_prim)
        d_node = self.dec_node_up3(fused_tumor_skips[3], fused_tumor_skips[2])
        d_node = self.dec_node_up2(d_node, fused_tumor_skips[1])
        d_node = self.dec_node_up1(d_node, fused_tumor_skips[0])
        out_gtvn = self.head_gtvn(d_node)
        out_ctv63 = self.head_ctv63(d_node)
        return (out_oar, out_gtvn, out_gtvp, out_ctv63, out_ctv70)
