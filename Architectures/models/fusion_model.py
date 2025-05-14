import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils.feature_extractor_block import FeatureExtractor

class FusionModel(nn.Module):
    def __init__(self):
        super(FusionModel, self).__init__()
        # Feature Extractor
        self.feature_extractor = FeatureExtractor(in_channels=4)
        
    def forward(self, x):
        # x: [B, C=6, H, W] => [bev_max, bev_std, front, back, right, left]

        # Extract individual parts
        x_bev = x[:, :2, :, :]              # Channels 0–1: BEV inputs
        x_views = x[:, 2:6, :, :]      # Channels 2–5: Front & Back Right & Left

        # Extract features
        x_features_views = self.feature_extractor(x_views)

        # Concatenate: BEV + front/back + right/left → [B, 6, H, W]
        x_combined = torch.cat((x_bev, x_features_views), dim=1)

        # Learnable channel-wise scaling → [B, 6, H, W]
        #x_out = self.learnable_channel(x_combined)
        x_out = x_combined

        return x_out