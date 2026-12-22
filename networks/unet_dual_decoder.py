import torch
import torch.nn as nn

class conv_block(nn.Module):

    def __init__(self, ch_in, ch_out):
        super(conv_block, self).__init__()
        self.conv = nn.Sequential(nn.Conv3d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True), nn.BatchNorm3d(ch_out), nn.ReLU(inplace=True), nn.Conv3d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True), nn.BatchNorm3d(ch_out), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.conv(x)

class up_conv(nn.Module):

    def __init__(self, ch_in, ch_out):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv3d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True), nn.BatchNorm3d(ch_out), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.up(x)

class UNetDualDecoder(nn.Module):

    def __init__(self, img_ch=4, output_ch=1):
        super(UNetDualDecoder, self).__init__()
        self.Maxpool = nn.MaxPool3d(kernel_size=2, stride=2)
        for i in range(1, 5):
            setattr(self, f'Conv1_{i}', conv_block(1, 64))
            setattr(self, f'Conv2_{i}', conv_block(64, 128))
            setattr(self, f'Conv3_{i}', conv_block(128, 256))
            setattr(self, f'Conv4_{i}', conv_block(256, 512))
        self.Up4 = up_conv(512, 256)
        self.Up_conv4 = conv_block(512, 256)
        self.Up3 = up_conv(256, 128)
        self.Up_conv3 = conv_block(256, 128)
        self.Up2 = up_conv(128, 64)
        self.Up_conv2 = conv_block(128, 64)
        self.Up4_2 = up_conv(512, 256)
        self.Up_conv4_2 = conv_block(512, 256)
        self.Up3_2 = up_conv(256, 128)
        self.Up_conv3_2 = conv_block(256, 128)
        self.Up2_2 = up_conv(128, 64)
        self.Up_conv2_2 = conv_block(128, 64)
        self.out = nn.Conv3d(64, 20, kernel_size=1)
        self.out1 = nn.Conv3d(64, 2, kernel_size=1)
        self.out2 = nn.Conv3d(64, 2, kernel_size=1)
        self.out3 = nn.Conv3d(64, 2, kernel_size=1)
        self.out4 = nn.Conv3d(64, 2, kernel_size=1)

    def forward(self, x_in, modality_combination=7):
        ct_input = x_in[:, 0:1, ...]
        mri_inputs = torch.split(x_in[:, 1:], 1, dim=1)
        if self.training:
            num_keep = torch.randint(0, 4, (1,)).item()
            keep_indices = torch.randperm(3)[:num_keep].tolist()
        else:
            modality_combinations = {0: [], 1: [0], 2: [1], 3: [2], 4: [0, 1], 5: [0, 2], 6: [1, 2], 7: [0, 1, 2]}
            keep_indices = modality_combinations.get(modality_combination, [])
        mri_inputs = [m if i in keep_indices else torch.zeros_like(m) for i, m in enumerate(mri_inputs)]
        channels = [ct_input] + mri_inputs
        x1_features, x2_features, x3_features, x4_features = ([], [], [], [])
        for i in range(4):
            conv1 = getattr(self, f'Conv1_{i + 1}')
            conv2 = getattr(self, f'Conv2_{i + 1}')
            conv3 = getattr(self, f'Conv3_{i + 1}')
            conv4 = getattr(self, f'Conv4_{i + 1}')
            x1 = conv1(channels[i])
            x2 = self.Maxpool(x1)
            x2 = conv2(x2)
            x3 = self.Maxpool(x2)
            x3 = conv3(x3)
            x4 = self.Maxpool(x3)
            x4 = conv4(x4)
            x1_features.append(x1)
            x2_features.append(x2)
            x3_features.append(x3)
            x4_features.append(x4)
        x1_concat = torch.stack(x1_features).sum(dim=0)
        x2_concat = torch.stack(x2_features).sum(dim=0)
        x3_concat = torch.stack(x3_features).sum(dim=0)
        x4_concat = torch.stack(x4_features).sum(dim=0)
        d4 = self.Up4(x4_concat)
        d4 = torch.cat((x3_concat, d4), dim=1)
        d4 = self.Up_conv4(d4)
        d3 = self.Up3(d4)
        d3 = torch.cat((x2_concat, d3), dim=1)
        d3 = self.Up_conv3(d3)
        d2 = self.Up2(d3)
        d2 = torch.cat((x1_concat, d2), dim=1)
        d2 = self.Up_conv2(d2)
        main_out = self.out(d2)
        d4_2 = self.Up4_2(x4_concat)
        d4_2 = torch.cat((x3_concat, d4_2), dim=1)
        d4_2 = self.Up_conv4_2(d4_2)
        d3_2 = self.Up3_2(d4_2)
        d3_2 = torch.cat((x2_concat, d3_2), dim=1)
        d3_2 = self.Up_conv3_2(d3_2)
        d2_2 = self.Up2_2(d3_2)
        d2_2 = torch.cat((x1_concat, d2_2), dim=1)
        d2_2 = self.Up_conv2_2(d2_2)
        out1 = self.out1(d2_2)
        out2 = self.out2(d2_2)
        out3 = self.out3(d2_2)
        out4 = self.out4(d2_2)
        return (main_out, out1, out2, out3, out4)
