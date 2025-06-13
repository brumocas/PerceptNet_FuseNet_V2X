import torch
import torch.nn as nn
import torchvision.models as models

"""
class UNet(nn.Module):
    def __init__(self, in_channels=1):
        super(UNet, self).__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )

        def up_conv(in_c, out_c):
            return nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2)

        # Load and adapt MobileNetV2
        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        if in_channels != 3:
            mobilenet.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)

        # Encoder
        self.enc_block1 = mobilenet.features[:4]    # → 1/2 → 24 ch
        self.enc_block2 = mobilenet.features[4:7]   # → 1/4 → 32 ch
        self.enc_block3 = mobilenet.features[7:14]  # → 1/8 → 96 ch
        self.enc_block4 = mobilenet.features[14:]   # → 1/32 → 1280 ch

        # Decoder
        self.up4 = up_conv(1280, 96)
        self.dec4 = conv_block(96 + 96, 96)

        self.up3 = up_conv(96, 64)
        self.dec3 = conv_block(64 + 32, 64)

        self.up2 = up_conv(64, 32)
        self.dec2 = conv_block(32 + 24, 32)

        self.up1 = up_conv(32, 16)
        self.dec1 = conv_block(16, 16)

        self.up0 = up_conv(16, 8)
        self.dec0 = conv_block(8, 8)

        self.final_conv = nn.Conv2d(8, in_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.enc_block1(x)  # 1/2
        x2 = self.enc_block2(x1) # 1/4
        x3 = self.enc_block3(x2) # 1/8
        x4 = self.enc_block4(x3) # 1/32

        d4 = self.up4(x4)
        d4 = self.dec4(torch.cat([d4, x3], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, x2], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, x1], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(d1)

        d0 = self.up0(d1)
        d0 = self.dec0(d0)

        out = self.final_conv(d0)
        return out
"""



class UNet(nn.Module):
    def __init__(self, in_channels=1):
        super(UNet, self).__init__()

        # Load MobileNetV2
        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

        # Modify the first conv layer to handle custom in_channels
        if in_channels != 3:
            mobilenet.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)

        # Encoder blocks with skip connection indices
        self.enc_block1 = mobilenet.features[:4]   # Output: 24 channels
        self.enc_block2 = mobilenet.features[4:7]  # Output: 32 channels
        self.enc_block3 = mobilenet.features[7:14] # Output: 96 channels
        self.enc_block4 = mobilenet.features[14:]  # Output: 1280 channels

        # Decoder blocks with skip connections
        self.dec4 = nn.Sequential(
            nn.Conv2d(1280, 96, kernel_size=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        )
        self.dec3 = nn.Sequential(
            nn.Conv2d(96 + 96, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(64 + 32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(32 + 24, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # Now 400x400
            nn.Conv2d(16, in_channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)   # Now 800x800
        )


    def forward(self, x):
        # Encoder
        x1 = self.enc_block1(x)  # -> 1/2 spatial, 24 ch
        x2 = self.enc_block2(x1) # -> 1/4 spatial, 32 ch
        x3 = self.enc_block3(x2) # -> 1/8 spatial, 96 ch
        x4 = self.enc_block4(x3) # -> 1/16 spatial, 1280 ch

        # Decoder with skip connections
        d4 = self.dec4(x4)  # upsampled
        d3 = self.dec3(torch.cat([d4, x3], dim=1))
        d2 = self.dec2(torch.cat([d3, x2], dim=1))
        d1 = self.dec1(torch.cat([d2, x1], dim=1))

        return d1 
