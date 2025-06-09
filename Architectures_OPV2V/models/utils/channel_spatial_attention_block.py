import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialChannelAttention(nn.Module):
    """
    Learns spatially varying channel weights. At init, all weights = 1.
    """
    def __init__(self, channels=6):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.spatial_attention = nn.Sequential(
            self.conv,
            nn.Sigmoid()
        )
        
        # Init so that sigmoid(conv(x)) = 1 → need conv(x) = large positive constant
        nn.init.constant_(self.conv.weight, 0)      # Zero out weight
        nn.init.constant_(self.conv.bias, 4.6)      # Large positive bias → sigmoid(4.6) ≈ 1.0

    def forward(self, x):
        weights = self.spatial_attention(x)
        output = x * weights
        return output