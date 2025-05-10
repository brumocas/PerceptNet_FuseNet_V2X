import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils.learnable_channel_model import ChannelwiseLearnableScale
from models.utils.light_unet_model import LightUNet
from models.utils.channel_attention_model import ChannelAttention

class PerceptNetFusionModel(nn.Module):
    def __init__(self):
        super(PerceptNetFusionModel, self).__init__()
        # U-Net model to process the front, back, right, and left side view channels (channels 3-6 of input)
        self.u_net = LightUNet(in_channels=4, out_channels=1)

    def forward(self, x):
        # x: [B, C=6, H, W] => [bev_max, bev_std, front, back, right, left]

        # Extract individual parts
        x_bev = x[:, :3, :, :]              # Channels 0–2: BEV inputs
        x_front_side = x[:, 3:7, :, :]      # Channels 3–7: Front & Back & Right & Left
    
        # Pass through the U-Net → [B, 1, H, W]
        x_features_out = self.u_net(x_front_side) 

        # Concatenate: BEV + Extracted Features → [B, 4, H, W]
        x_combined = torch.cat((x_bev, x_features_out), dim=1)

        return x_combined