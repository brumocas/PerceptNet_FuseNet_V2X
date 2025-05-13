import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils.channel_attention_block import ChannelAttention

class PerceptNetFusionModel(nn.Module):
    def __init__(self):
        super(PerceptNetFusionModel, self).__init__()

        # Front & Back & Right & Left channel attention
        self.attention = ChannelAttention(
            image_size = 640,
            patch_size = 16,
            dim = 256,
            depth = 6,
            heads = 8,
            mlp_dim = 1024,
            channels = 4
        )

    def forward(self, x):
        # x: [B, C=6, H, W] => [bev_max, bev_std, front, back, right, left]

        # Extract individual parts
        x_bev = x[:, 1:3, :, :]              # Channels 0–2: BEV inputs
        x_front_side = x[:, 3:7, :, :]      # Channels 3–7: Front & Back & Right & Left
    
        # Pass through the U-Net → [B, 1, H, W]
        x_features_out = self.attention(x_front_side) 

        # Concatenate: BEV + Extracted Features → [B, 6, H, W]
        x_combined = torch.cat((x_bev, x_features_out), dim=1)
        
        return x_combined