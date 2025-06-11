import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import SqueezeExcitation
from models.utils.feature_extractor_block import FeatureExtractor
from models.utils.single_feature_extractor import SingleFeatureExtractor

class FusionModel(nn.Module):
    def __init__(self):
        super(FusionModel, self).__init__()
        """ 
        # First Implementation
        # Feature Extractor
        self.feature_extractor = FeatureExtractor(in_channels=4)
        """

        # Single Feature Extractors
        self.front_extractor = SingleFeatureExtractor(in_channels=1)
        self.back_extractor = SingleFeatureExtractor(in_channels=1)
        self.left_extractor = SingleFeatureExtractor(in_channels=1)
        self.right_extractor = SingleFeatureExtractor(in_channels=1)

        # SE Block
        self.attention = SqueezeExcitation(input_channels=6, squeeze_channels=16)
        
        
    def forward(self, x):
        # x: [B, C=6, H, W] => [bev_max, bev_std, front, back, right, left]
        """
        # First Implementation
        # Extract individual parts
        x_bev = x[:, :2, :, :]              # Channels 0–1: BEV inputs
        x_views = x[:, 2:6, :, :]      # Channels 2–5: Front & Back Right & Left

        # Extract features
        x_features_views = self.feature_extractor(x_views)

        # Concatenate: BEV + front/back + right/left → [B, 6, H, W]
        x_combined = torch.cat((x_bev, x_features_views), dim=1)
        """

        # Divide individual parts
        x_bev = x[:, :2, :, :]   
        x_front = x[:, 2:3, :, :]  
        x_back = x[:, 3:4, :, :]  
        x_left = x[:, 4:5, :, :] 
        x_right = x[:, 5:6, :, :] 

        # Extract features
        x_front_features = self.front_extractor(x_front)
        x_back_features = self.back_extractor(x_back)
        x_left_features = self.left_extractor(x_left)
        x_right_features = self.right_extractor(x_right)

        # Concat features
        x = torch.cat((x_bev, x_front_features, x_back_features, x_left_features, x_right_features), dim=1)

        # Attention block
        x = self.attention(x)

        return x