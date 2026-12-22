"""
Created on Sun Apr 10 15:04:06 2022

@author: leeh43
"""
from typing import Tuple
import torch.nn as nn
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from typing import Union
from networks.uxnet_encoder import uxnet_conv
import torch

class UXNET_mutil_encode(nn.Module):

    def __init__(self, in_chans=1, out_chans=13, depths=[2, 2, 2, 2], feat_size=[48, 96, 192, 384], drop_path_rate=0, layer_scale_init_value=1e-06, hidden_size: int=768, norm_name: Union[Tuple, str]='instance', conv_block: bool=True, res_block: bool=True, spatial_dims=3) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.depths = depths
        self.drop_path_rate = drop_path_rate
        self.feat_size = feat_size
        self.layer_scale_init_value = layer_scale_init_value
        self.out_indice = []
        for i in range(len(self.feat_size)):
            self.out_indice.append(i)
        self.spatial_dims = spatial_dims
        self.uxnet_3d_1 = uxnet_conv(in_chans=self.in_chans, depths=self.depths, dims=self.feat_size, drop_path_rate=self.drop_path_rate, layer_scale_init_value=1e-06, out_indices=self.out_indice)
        self.uxnet_3d_2 = uxnet_conv(in_chans=self.in_chans, depths=self.depths, dims=self.feat_size, drop_path_rate=self.drop_path_rate, layer_scale_init_value=1e-06, out_indices=self.out_indice)
        self.uxnet_3d_3 = uxnet_conv(in_chans=self.in_chans, depths=self.depths, dims=self.feat_size, drop_path_rate=self.drop_path_rate, layer_scale_init_value=1e-06, out_indices=self.out_indice)
        self.uxnet_3d_4 = uxnet_conv(in_chans=self.in_chans, depths=self.depths, dims=self.feat_size, drop_path_rate=self.drop_path_rate, layer_scale_init_value=1e-06, out_indices=self.out_indice)
        self.encoder1_1 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.in_chans, out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder1_2 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.in_chans, out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder1_3 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.in_chans, out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder1_4 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.in_chans, out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder2_1 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[1], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder2_2 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[1], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder2_3 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[1], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder2_4 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[1], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder3_1 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[1], out_channels=self.feat_size[2], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder3_2 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[1], out_channels=self.feat_size[2], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder3_3 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[1], out_channels=self.feat_size[2], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder3_4 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[1], out_channels=self.feat_size[2], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder4_1 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[2], out_channels=self.feat_size[3], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder4_2 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[2], out_channels=self.feat_size[3], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder4_3 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[2], out_channels=self.feat_size[3], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder4_4 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[2], out_channels=self.feat_size[3], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder5_1 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[3], out_channels=self.hidden_size, kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder5_2 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[3], out_channels=self.hidden_size, kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder5_3 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[3], out_channels=self.hidden_size, kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.encoder5_4 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[3], out_channels=self.hidden_size, kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.decoder5 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.hidden_size, out_channels=self.feat_size[3], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder4 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[3], out_channels=self.feat_size[2], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder3 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[2], out_channels=self.feat_size[1], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder2 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[1], out_channels=self.feat_size[0], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder1 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.decoder5_2 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.hidden_size, out_channels=self.feat_size[3], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder4_2 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[3], out_channels=self.feat_size[2], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder3_2 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[2], out_channels=self.feat_size[1], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder2_2 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[1], out_channels=self.feat_size[0], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder5_3 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.hidden_size, out_channels=self.feat_size[3], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder4_3 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[3], out_channels=self.feat_size[2], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder3_3 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[2], out_channels=self.feat_size[1], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder2_3 = UnetrUpBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[1], out_channels=self.feat_size[0], kernel_size=3, upsample_kernel_size=2, norm_name=norm_name, res_block=res_block)
        self.decoder1 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.decoder1_1 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.decoder1_2 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.decoder1_3 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.decoder1_4 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)
        self.out = UnetOutBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.out_chans)
        self.out1 = UnetOutBlock(spatial_dims=spatial_dims, in_channels=32, out_channels=2)
        self.out2 = UnetOutBlock(spatial_dims=spatial_dims, in_channels=32, out_channels=2)
        self.out3 = UnetOutBlock(spatial_dims=spatial_dims, in_channels=32, out_channels=2)
        self.out4 = UnetOutBlock(spatial_dims=spatial_dims, in_channels=32, out_channels=2)

    def forward(self, x_in, modality_combination=7):
        ct_input = x_in[:, 0:1, ...]
        mri_inputs = torch.split(x_in[:, 1:], 1, dim=1)
        if self.training:
            num_keep = torch.randint(0, 4, (1,)).item()
            keep_indices = torch.randperm(3)[:num_keep].tolist()
        else:
            if modality_combination is None:
                raise ValueError('modality_combination must be specified in test mode (1-7)')
            modality_combinations = {0: [], 1: [0], 2: [1], 3: [2], 4: [0, 1], 5: [0, 2], 6: [1, 2], 7: [0, 1, 2]}
            keep_indices = modality_combinations.get(modality_combination)
            if keep_indices is None:
                raise ValueError('modality_combination must be an integer between 1 and 7')
        mri_inputs = [m if i in keep_indices else torch.zeros_like(m) for i, m in enumerate(mri_inputs)]
        outs_1 = self.uxnet_3d_1(ct_input)
        outs_2 = self.uxnet_3d_2(mri_inputs[0])
        outs_3 = self.uxnet_3d_3(mri_inputs[1])
        outs_4 = self.uxnet_3d_4(mri_inputs[2])
        enc1_1 = self.encoder1_1(ct_input)
        enc1_2 = self.encoder1_2(mri_inputs[0])
        enc1_3 = self.encoder1_3(mri_inputs[1])
        enc1_4 = self.encoder1_4(mri_inputs[2])
        enc1_concat = enc1_1 + enc1_2 + enc1_3 + enc1_4
        enc2_1 = self.encoder2_1(outs_1[0])
        enc2_2 = self.encoder2_2(outs_2[0])
        enc2_3 = self.encoder2_3(outs_3[0])
        enc2_4 = self.encoder2_4(outs_4[0])
        enc2_concat = enc2_1 + enc2_2 + enc2_3 + enc2_4
        enc3_1 = self.encoder3_1(outs_1[1])
        enc3_2 = self.encoder3_2(outs_2[1])
        enc3_3 = self.encoder3_3(outs_3[1])
        enc3_4 = self.encoder3_4(outs_4[1])
        enc3_concat = enc3_1 + enc3_2 + enc3_3 + enc3_4
        enc4_1 = self.encoder4_1(outs_1[2])
        enc4_2 = self.encoder4_2(outs_2[2])
        enc4_3 = self.encoder4_3(outs_3[2])
        enc4_4 = self.encoder4_4(outs_4[2])
        enc4_concat = enc4_1 + enc4_2 + enc4_3 + enc4_4
        enc_hidden_1 = self.encoder5_1(outs_1[3])
        enc_hidden_2 = self.encoder5_2(outs_2[3])
        enc_hidden_3 = self.encoder5_3(outs_3[3])
        enc_hidden_4 = self.encoder5_4(outs_4[3])
        enc_hidden = enc_hidden_1 + enc_hidden_2 + enc_hidden_3 + enc_hidden_4
        dec3 = self.decoder5(enc_hidden, enc4_concat)
        dec2 = self.decoder4(dec3, enc3_concat)
        dec1 = self.decoder3(dec2, enc2_concat)
        dec0 = self.decoder2(dec1, enc1_concat)
        out = self.decoder1(dec0)
        dec3_2 = self.decoder5_2(enc_hidden, enc4_concat)
        dec2_2 = self.decoder4_2(dec3_2, enc3_concat)
        dec1_2 = self.decoder3_2(dec2_2, enc2_concat)
        dec0_2 = self.decoder2_2(dec1_2, enc1_concat)
        dec3_3 = self.decoder5_2(enc_hidden, enc4_concat)
        dec2_3 = self.decoder4_2(dec3_3, enc3_concat)
        dec1_3 = self.decoder3_2(dec2_3, enc2_concat)
        dec0_3 = self.decoder2_2(dec1_3, enc1_concat)
        out1 = self.decoder1_1(dec0_2)
        out2 = self.decoder1_2(dec0_2)
        out3 = self.decoder1_3(dec0_3)
        out4 = self.decoder1_4(dec0_3)
        return (self.out(out), self.out1(out1), self.out2(out2), self.out3(out3), self.out4(out4))
