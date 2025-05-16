import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelwiseLearnableScale(nn.Module):
    def __init__(self, num_channels=6, bev_channels=2, side_channels=4, mode='affine', use_sigmoid=True):
        
        super().__init__()
        self.num_channels = num_channels
        self.bev_channels = bev_channels
        self.side_channels = side_channels
        self.mode = mode
        self.use_sigmoid = use_sigmoid
        
        # Basic learnable parameters
        if self.mode == 'scale':
            # Simple scaling: one parameter per channel
            self.scale = nn.Parameter(torch.ones(num_channels))
            
        elif self.mode == 'affine':
            # Affine transformation: scale and bias per channel
            self.scale = nn.Parameter(torch.ones(num_channels))
            self.bias = nn.Parameter(torch.zeros(num_channels))
            
        elif self.mode == 'group':
            # Separate parameters for BEV and side view channels
            self.bev_scale = nn.Parameter(torch.ones(bev_channels))
            self.bev_bias = nn.Parameter(torch.zeros(bev_channels))
            self.side_scale = nn.Parameter(torch.ones(side_channels))
            self.side_bias = nn.Parameter(torch.zeros(side_channels))
            
            
    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        
        if self.mode == 'scale':
            # Simple scaling with optional sigmoid
            if self.use_sigmoid:
                scale = 2 * torch.sigmoid(self.scale)  # Scale range [0, 2]
            else:
                scale = self.scale
                
            return x * scale.view(1, -1, 1, 1)  # Broadcast across B, H, W
            
        elif self.mode == 'affine':
            # Affine transformation (scale and bias)
            if self.use_sigmoid:
                scale = 2 * torch.sigmoid(self.scale)  # Scale range [0, 2]
            else:
                scale = self.scale
                
            return x * scale.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
            
        elif self.mode == 'group':
            # Group-wise scaling (separate for BEV and side view)
            if self.use_sigmoid:
                bev_scale = 2 * torch.sigmoid(self.bev_scale)
                side_scale = 2 * torch.sigmoid(self.side_scale)
            else:
                bev_scale = self.bev_scale
                side_scale = self.side_scale
                
            # Split the input tensor
            bev_features = x[:, :self.bev_channels]
            side_features = x[:, self.bev_channels:]
            
            # Apply group-specific transformations
            bev_out = bev_features * bev_scale.view(1, -1, 1, 1) + self.bev_bias.view(1, -1, 1, 1)
            side_out = side_features * side_scale.view(1, -1, 1, 1) + self.side_bias.view(1, -1, 1, 1)
            
            # Concatenate the results
            return torch.cat([bev_out, side_out], dim=1)
        
        # Default return if mode is not recognized
        return x