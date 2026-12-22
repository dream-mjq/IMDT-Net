import math
from typing import Sequence, Tuple, Union
import torch
from torch import nn
from monai.networks.blocks.dynunet_block import UnetOutBlock, UnetResBlock

def _truncated_normal_(module):
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.LayerNorm):
        nn.init.constant_(module.bias, 0)
        nn.init.constant_(module.weight, 1.0)

class EfficientPairedAttention(nn.Module):

    def __init__(self, input_size: int, hidden_size: int, proj_size: int, num_heads: int=4, dropout_rate: float=0.1):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError('hidden_size must be divisible by num_heads')
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.temperature2 = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkvv = nn.Linear(hidden_size, hidden_size * 4, bias=False)
        self.EF = nn.Parameter(torch.empty(input_size, proj_size))
        nn.init.uniform_(self.EF, -1.0 / math.sqrt(proj_size), 1.0 / math.sqrt(proj_size))
        self.attn_drop = nn.Dropout(dropout_rate)
        self.attn_drop_2 = nn.Dropout(dropout_rate)

    def forward(self, x):
        batch_size, token_count, channels = x.shape
        qkvv = self.qkvv(x).reshape(batch_size, token_count, 4, self.num_heads, channels // self.num_heads)
        qkvv = qkvv.permute(2, 0, 3, 1, 4)
        query, key, value_channel, value_spatial = qkvv.unbind(0)
        query = query.transpose(-2, -1)
        key = key.transpose(-2, -1)
        value_channel = value_channel.transpose(-2, -1)
        value_spatial = value_spatial.transpose(-2, -1)
        key_projected = torch.einsum('bhdn,nk->bhdk', key, self.EF)
        value_spatial_projected = torch.einsum('bhdn,nk->bhdk', value_spatial, self.EF)
        query = nn.functional.normalize(query, dim=-1)
        key = nn.functional.normalize(key, dim=-1)
        channel_attention = query @ key.transpose(-2, -1) * self.temperature
        channel_attention = self.attn_drop(channel_attention.softmax(dim=-1))
        channel_output = (channel_attention @ value_channel).permute(0, 3, 1, 2).reshape(batch_size, token_count, channels)
        spatial_attention = query.permute(0, 1, 3, 2) @ key_projected * self.temperature2
        spatial_attention = self.attn_drop_2(spatial_attention.softmax(dim=-1))
        spatial_output = spatial_attention @ value_spatial_projected.transpose(-2, -1)
        spatial_output = spatial_output.permute(0, 3, 1, 2).reshape(batch_size, token_count, channels)
        return channel_output + spatial_output

class UNETRPPTransformerBlock(nn.Module):

    def __init__(self, input_size: int, hidden_size: int, proj_size: int, num_heads: int=4):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.gamma = nn.Parameter(1e-06 * torch.ones(hidden_size))
        self.epa = EfficientPairedAttention(input_size, hidden_size, proj_size, num_heads)
        self.conv = UnetResBlock(3, hidden_size, hidden_size, kernel_size=3, stride=1, norm_name='batch')
        self.proj = nn.Sequential(nn.Dropout3d(0.1, False), nn.Conv3d(hidden_size, hidden_size, kernel_size=1))
        self.pos_embed = nn.Parameter(torch.zeros(1, input_size, hidden_size))

    def forward(self, x):
        batch_size, channels, height, width, depth = x.shape
        tokens = x.reshape(batch_size, channels, height * width * depth).permute(0, 2, 1)
        if tokens.shape[1] != self.pos_embed.shape[1]:
            raise ValueError(f'UNETR++ positional embedding expects {self.pos_embed.shape[1]} tokens, got {tokens.shape[1]}')
        attention = tokens + self.pos_embed
        attention = attention + self.gamma * self.epa(self.norm(attention))
        attention = attention.reshape(batch_size, height, width, depth, channels).permute(0, 4, 1, 2, 3)
        return attention + self.proj(self.conv(attention))

class UNETRPPModalityEncoder(nn.Module):

    def __init__(self, img_size: Sequence[int], feature_size: int, depths: Sequence[int], proj_sizes: Sequence[int], num_heads: int, dropout_rate: float):
        super().__init__()
        self.dims = (feature_size * 2, feature_size * 4, feature_size * 8, feature_size * 16)
        stage_shapes = []
        current_shape = tuple((size // 4 for size in img_size))
        stage_shapes.append(current_shape)
        for _ in range(3):
            current_shape = tuple((size // 2 for size in current_shape))
            stage_shapes.append(current_shape)
        self.stage_shapes = tuple(stage_shapes)
        self.downsample_layers = nn.ModuleList([nn.Sequential(nn.Conv3d(1, self.dims[0], kernel_size=4, stride=4, bias=False), nn.GroupNorm(1, self.dims[0]))])
        for stage_index in range(3):
            self.downsample_layers.append(nn.Sequential(nn.Conv3d(self.dims[stage_index], self.dims[stage_index + 1], kernel_size=2, stride=2, bias=False), nn.Dropout3d(dropout_rate) if dropout_rate > 0 else nn.Identity(), nn.GroupNorm(self.dims[stage_index], self.dims[stage_index + 1])))
        self.stages = nn.ModuleList()
        for stage_index, (shape, channels, depth, proj_size) in enumerate(zip(self.stage_shapes, self.dims, depths, proj_sizes)):
            stage_blocks = [UNETRPPTransformerBlock(math.prod(shape), channels, proj_size, num_heads=num_heads) for _ in range(depth)]
            self.stages.append(nn.Sequential(*stage_blocks))
        self.apply(_truncated_normal_)

    def forward(self, x):
        features = []
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = stage(downsample(x))
            features.append(x)
        return features

class UNETRPPUpBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, out_size: int, upsample_kernel_size: int, proj_size: int, num_heads: int, norm_name: Union[Tuple, str], conv_decoder: bool=False):
        super().__init__()
        self.transp_conv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=upsample_kernel_size, stride=upsample_kernel_size, bias=False)
        if conv_decoder:
            self.decoder = UnetResBlock(3, out_channels, out_channels, kernel_size=3, stride=1, norm_name=norm_name)
        else:
            self.decoder = nn.Sequential(*[UNETRPPTransformerBlock(out_size, out_channels, proj_size, num_heads=num_heads) for _ in range(3)])

    def forward(self, x, skip):
        x = self.transp_conv(x)
        if x.shape != skip.shape:
            raise ValueError(f'UNETR++ decoder and skip shapes do not match: {x.shape} vs {skip.shape}')
        return self.decoder(x + skip)

class UNETRPPDecoder(nn.Module):

    def __init__(self, img_size: Sequence[int], feature_size: int, dims: Sequence[int], proj_sizes: Sequence[int], num_heads: int, norm_name: Union[Tuple, str], out_channels: Union[int, None]):
        super().__init__()
        stage_shapes = [tuple((size // 4 for size in img_size))]
        for _ in range(3):
            stage_shapes.append(tuple((size // 2 for size in stage_shapes[-1])))
        self.decoder5 = UNETRPPUpBlock(dims[3], dims[2], math.prod(stage_shapes[2]), 2, proj_sizes[2], num_heads, norm_name)
        self.decoder4 = UNETRPPUpBlock(dims[2], dims[1], math.prod(stage_shapes[1]), 2, proj_sizes[1], num_heads, norm_name)
        self.decoder3 = UNETRPPUpBlock(dims[1], dims[0], math.prod(stage_shapes[0]), 2, proj_sizes[0], num_heads, norm_name)
        self.decoder2 = UNETRPPUpBlock(dims[0], feature_size, math.prod(img_size), 4, proj_sizes[0], num_heads, norm_name, conv_decoder=True)
        self.out = UnetOutBlock(3, feature_size, out_channels) if out_channels is not None else None

    def decode_features(self, features, shallow_feature):
        enc1, enc2, enc3, enc4 = features
        dec3 = self.decoder5(enc4, enc3)
        dec2 = self.decoder4(dec3, enc2)
        dec1 = self.decoder3(dec2, enc1)
        return self.decoder2(dec1, shallow_feature)

    def forward(self, features, shallow_feature):
        decoded = self.decode_features(features, shallow_feature)
        return self.out(decoded) if self.out is not None else decoded

class UNETRPPDecoderInputAdapter(nn.Module):
    """Branch-specific feature projections applied before a decoder."""

    def __init__(self, dims: Sequence[int], shallow_channels: int):
        super().__init__()
        self.stage_adapters = nn.ModuleList([nn.Conv3d(channels, channels, kernel_size=1, bias=False) for channels in dims])
        self.shallow_adapter = nn.Conv3d(shallow_channels, shallow_channels, kernel_size=1, bias=False)

    def forward(self, features, shallow_feature):
        if len(features) != len(self.stage_adapters):
            raise ValueError(f'expected {len(self.stage_adapters)} decoder feature stages, got {len(features)}')
        adapted_features = [adapter(feature) for adapter, feature in zip(self.stage_adapters, features)]
        return (adapted_features, self.shallow_adapter(shallow_feature))

class UNETRPP4E2D(nn.Module):

    def __init__(self, in_channels: int=4, out_channels: int=20, img_size: Union[Sequence[int], int]=(96, 96, 96), feature_size: int=16, num_heads: int=4, depths: Sequence[int]=(3, 3, 3, 3), proj_sizes: Sequence[int]=(64, 64, 64, 32), norm_name: Union[Tuple, str]='instance', dropout_rate: float=0.0, modality_code: Union[int, None]=None, enable_robust_training: bool=True):
        super().__init__()
        if in_channels != 4:
            raise ValueError('UNETRPP4E2D expects four input modalities')
        if isinstance(img_size, int):
            img_size = (img_size, img_size, img_size)
        self.img_size = tuple((int(size) for size in img_size))
        if len(self.img_size) != 3 or any((size % 32 != 0 for size in self.img_size)):
            raise ValueError('img_size must contain three dimensions divisible by 32')
        if len(depths) != 4 or len(proj_sizes) != 4:
            raise ValueError('depths and proj_sizes must each contain four values')
        self.modality_code = modality_code
        self.enable_robust_training = enable_robust_training
        dims = (feature_size * 2, feature_size * 4, feature_size * 8, feature_size * 16)
        self.encoders = nn.ModuleList([UNETRPPModalityEncoder(self.img_size, feature_size, depths, proj_sizes, num_heads, dropout_rate) for _ in range(in_channels)])
        self.encoder1 = UnetResBlock(3, in_channels, feature_size, kernel_size=3, stride=1, norm_name=norm_name)
        self.decoder_organ_input = UNETRPPDecoderInputAdapter(dims, feature_size)
        self.decoder_multitask_input = UNETRPPDecoderInputAdapter(dims, feature_size)
        self.decoder_organ = UNETRPPDecoder(self.img_size, feature_size, dims, proj_sizes, num_heads, norm_name, out_channels)
        self.decoder_multitask = UNETRPPDecoder(self.img_size, feature_size, dims, proj_sizes, num_heads, norm_name, None)
        self.out_gtv_n = UnetOutBlock(3, feature_size, 2)
        self.out_gtv_p = UnetOutBlock(3, feature_size, 2)
        self.out_ctv_63 = UnetOutBlock(3, feature_size, 2)
        self.out_ctv_70 = UnetOutBlock(3, feature_size, 2)

    def get_mask_from_code(self, code, batch_size, device):
        modality_indices = {0: (), 1: (1,), 2: (2,), 3: (3,), 4: (1, 2), 5: (1, 3), 6: (2, 3), 7: (1, 2, 3)}
        if code not in modality_indices:
            raise ValueError('modality_code must be between 0 and 7')
        modality_mask = torch.zeros((batch_size, 4), device=device, dtype=torch.bool)
        modality_mask[:, 0] = True
        if modality_indices[code]:
            modality_mask[:, modality_indices[code]] = True
        return modality_mask

    def _get_modality_mask(self, x, modality_mask, modality_code):
        batch_size = x.shape[0]
        if modality_mask is not None:
            modality_mask = torch.as_tensor(modality_mask, device=x.device, dtype=torch.bool)
            if modality_mask.ndim == 1:
                modality_mask = modality_mask.unsqueeze(0)
            if modality_mask.shape[1] != 4 or modality_mask.shape[0] not in (1, batch_size):
                raise ValueError('modality_mask must have shape [4] or [batch, 4]')
            modality_mask = modality_mask.expand(batch_size, -1).clone()
            modality_mask[:, 0] = True
            return modality_mask
        if modality_code is None:
            modality_code = self.modality_code
        if modality_code is not None:
            return self.get_mask_from_code(modality_code, batch_size, x.device)
        if self.training and self.enable_robust_training:
            modality_mask = torch.ones((batch_size, 4), device=x.device, dtype=torch.bool)
            for batch_index in range(batch_size):
                if torch.rand(1).item() > 0.3:
                    num_drop = torch.randint(1, 4, (1,)).item()
                    drop_indices = torch.randperm(3, device=x.device)[:num_drop] + 1
                    modality_mask[batch_index, drop_indices] = False
            return modality_mask
        return torch.ones((batch_size, 4), device=x.device, dtype=torch.bool)

    def forward(self, x, modality_mask=None, modality_code=None):
        if x.ndim != 5 or x.shape[1] != 4:
            raise ValueError(f'expected input with shape [batch, 4, depth, height, width], got {tuple(x.shape)}')
        if tuple(x.shape[2:]) != self.img_size:
            raise ValueError(f'expected spatial size {self.img_size}, got {tuple(x.shape[2:])}')
        modality_mask = self._get_modality_mask(x, modality_mask, modality_code)
        masked_input = x * modality_mask[:, :, None, None, None].to(dtype=x.dtype)
        fused_features = [None, None, None, None]
        for modality_index, encoder in enumerate(self.encoders):
            modality_features = encoder(masked_input[:, modality_index:modality_index + 1])
            available = modality_mask[:, modality_index].view(-1, 1, 1, 1, 1).to(dtype=x.dtype)
            for stage_index, feature in enumerate(modality_features):
                masked_feature = feature * available
                if fused_features[stage_index] is None:
                    fused_features[stage_index] = masked_feature
                else:
                    fused_features[stage_index] = fused_features[stage_index] + masked_feature
        modality_count = modality_mask.sum(dim=1).clamp_min(1).view(-1, 1, 1, 1, 1).to(dtype=x.dtype)
        fused_features = [feature / modality_count for feature in fused_features]
        shallow_feature = self.encoder1(masked_input)
        organ_features, organ_shallow_feature = self.decoder_organ_input(fused_features, shallow_feature)
        multitask_features_input, multitask_shallow_feature = self.decoder_multitask_input(fused_features, shallow_feature)
        organ_logits = self.decoder_organ(organ_features, organ_shallow_feature)
        multitask_features = self.decoder_multitask.decode_features(multitask_features_input, multitask_shallow_feature)
        return (organ_logits, self.out_gtv_n(multitask_features), self.out_gtv_p(multitask_features), self.out_ctv_63(multitask_features), self.out_ctv_70(multitask_features))
