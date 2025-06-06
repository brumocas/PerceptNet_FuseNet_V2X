import torch
import torch.nn as nn
import torch.nn.functional as F

class BEVEncoderDecoder(nn.Module):
    def __init__(self, in_ch=4):  # 4 single-channel views
        super().__init__()

        class ConvBlock(nn.Module):
            def __init__(self, in_channels, out_channels):
                super().__init__()
                self.block = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, 3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            def forward(self, x):
                return self.block(x)

        self.enc1 = ConvBlock(in_ch, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(256, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        self.final = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):  # x: (B, 4, H, W)
        e1 = self.enc1(x)              # (B, 64, H, W)
        e2 = self.enc2(self.pool1(e1))       # (B, 128, H/2, W/2)
        e3 = self.enc3(self.pool2(e2))       # (B, 256, H/4, W/4)
        b = self.bottleneck(self.pool3(e3))  # (B, 512, H/8, W/8)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.final(d1)  # (B, 1, H, W)


# ----------------- Usage -----------------
if __name__ == "__main__":
    model = BEVEncoderDecoder()
    x = torch.randn(2, 6, 800, 800)            # Input: 4 single-channel views
    target = torch.randn(2, 1, 800, 800)       # Target: height map (1 channel)

    output = model(x)
    print(f"Output shape: {output.shape}")     # Expect: (2, 1, 800, 800)

    #loss = F.l1_loss(output, target)
    loss = F.mse_loss(output, target)
    print(f"Test loss: {loss.item():.4f}")

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters: {num_params/1e6} (M)")

