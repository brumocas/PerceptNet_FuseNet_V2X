import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils.learnable_channel_model import ChannelwiseLearnableScale
from models.utils.light_unet_model import LightUNet

class FusionModel(nn.Module):
    def __init__(self):
        super(FusionModel, self).__init__()
        # U-Net model to process the front and back view channels (channels 2 and 3 of input)
        self.front_back_u_net = LightUNet(in_channels=2, out_channels=2)
        
        # U-Net model to process the right and left side view channels (channels 4 and 5 of input)
        self.r_side_l_side = LightUNet(in_channels=2, out_channels=2)
        
        # Learnable channel-wise scaling module.
        self.learnable_channel = ChannelwiseLearnableScale(num_channels=6)


    def forward(self, x):
        # x: [B, C=6, H, W] => [bev_max, bev_std, front, back, right, left]

        # Extract individual parts
        x_bev = x[:, :2, :, :]              # Channels 0–1: BEV inputs
        x_front_back = x[:, 2:4, :, :]      # Channels 2–3: Front & Back
        x_r_side_l_side = x[:, 4:6, :, :]   # Channels 4–5: Right & Left

        # Pass through respective U-Nets
        x_fb_out = self.front_back_u_net(x_front_back)        # → [B, 2, H, W]
        x_rl_out = self.r_side_l_side(x_r_side_l_side)        # → [B, 2, H, W]

        # Concatenate: BEV + front/back + right/left → [B, 6, H, W]
        x_combined = torch.cat((x_bev, x_fb_out, x_rl_out), dim=1)

        # Learnable channel-wise scaling → [B, 6, H, W]
        x_out = self.learnable_channel(x_combined)

        return x_out