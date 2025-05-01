import torch
import torch.nn as nn

class ChannelwiseMultiHeadAttention(nn.Module):
    def __init__(self, num_channels=6, num_heads=2, max_len=5000):
        super().__init__()
        assert num_channels % num_heads == 0, "num_channels must be divisible by num_heads"

        self.num_channels = num_channels
        self.num_heads = num_heads
        self.mha = nn.MultiheadAttention(embed_dim=num_channels, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(num_channels)
        self.proj = nn.Linear(num_channels, num_channels)  # optional projection layer

        # Learnable positional encoding (initialized randomly)
        self.positional_encoding = nn.Parameter(torch.zeros(max_len, num_channels))

    def forward(self, x):
        # x: [B, C=6, H, W] (PyTorch NCHW format)
        B, C, H, W = x.shape
        assert C == self.num_channels, f"Expected {self.num_channels} channels"

        # Rearrange to [B, H*W, C] to attend across channels per spatial location
        x_flat = x.view(B, C, H * W).permute(0, 2, 1)  # [B, HW, C]

        # Get the positional encoding for the current sequence length (H * W)
        positional_encoding = self.positional_encoding[:H * W, :].unsqueeze(0).expand(B, -1, -1)
        
        # Add positional encoding to the flattened input
        x_flat += positional_encoding

        # Apply attention
        attn_out, _ = self.mha(x_flat, x_flat, x_flat)  # [B, HW, C]

        # Optional projection + residual + norm
        out = self.proj(attn_out) + x_flat
        out = self.norm(out)

        # Reshape back to [B, C, H, W]
        out = out.permute(0, 2, 1).view(B, C, H, W)
        return out

