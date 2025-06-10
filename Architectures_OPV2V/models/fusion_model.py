import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils.channel_attention_block import FusionTransformer
from models.utils.feature_extractor_block import FeatureExtractor
from models.utils.channel_spatial_attention_block import SpatialChannelAttention
from torchvision.ops import SqueezeExcitation


class FusionModel(nn.Module):
    def __init__(self):
        super(FusionModel, self).__init__()
        # Feature Extractor
        self.feature_extractor = FeatureExtractor(in_channels=4)
        # Fusion Transformer
        #self.transformer = FusionTransformer(in_channels=6, embed_dim=256, patch_size=16, n_head=8, n_layers=4, image_size=800)
        #self.transformer = SpatialChannelAttention(channels=6)
        self.transformer = SqueezeExcitation(input_channels=6, squeeze_channels=16)

    def forward(self, x):
        # Extract features
        x = self.feature_extractor(x)
        # Pass through the attention block
        x = self.transformer(x)
        return x
    