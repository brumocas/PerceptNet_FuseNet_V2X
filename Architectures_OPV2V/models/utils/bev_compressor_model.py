import torch
import torch.nn as nn
from models.utils.eca_block import ECABlock

class BEVCompressor(nn.Module):
    def __init__(self, in_channels=12, out_channels=3):
        super().__init__()
        self.compress = nn.Sequential(
            # Initial expansion
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ECABlock(128),

            # Mid expansion
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            ECABlock(256),

            # Peak channels 
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            ECABlock(256),

            # Begin reduction
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ECABlock(128),

            # Final layers
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ECABlock(64),

            nn.Conv2d(64, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return self.compress(x)