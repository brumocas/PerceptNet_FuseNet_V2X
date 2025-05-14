import torch
import torch.nn.functional as F
from torch import nn


class FeatureExtractor(nn.Module):
    def __init__(self, in_channels):
        super(FeatureExtractor, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 4, kernel_size=3, padding=1), nn.ReLU()
        )

    def forward(self, x):
        # Split views    
        x_bev = x[:, :2, :, :]  # BEV inputs
        x_views = x[:, 2:6, :, :]  # Front & Back Right & Left
        
        # Process BEV inputs
        x_views = self.encoder(x_views)
        x_views = self.decoder(x_views)
        
        # Concatenate BEV and views feature
        x = torch.cat((x_bev, x_views), dim=1) 
        
        return x

