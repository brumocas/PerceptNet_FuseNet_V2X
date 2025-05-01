import torch
import torch.nn as nn

class ChannelwiseLearnableScale(nn.Module):
    def __init__(self, num_channels=6):
        super().__init__()
        # One learnable scalar per channel
        self.scale = nn.Parameter(torch.ones(num_channels))  # Initialized to 1

    def forward(self, x):
        # x: [B, C, H, W]
        return x * self.scale.view(1, -1, 1, 1)  # Broadcast across B, H, W