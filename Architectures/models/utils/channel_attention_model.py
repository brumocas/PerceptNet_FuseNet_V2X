import torch
from torch import nn
import torch.nn.functional as F
import math


class ChannelAttention(nn.Module):
    """
    A simplified implementation of attention between 2D feature maps (channels).
    
    This module performs cross-channel attention, allowing each channel to attend to
    information from all other channels, while preserving the 2D spatial structure.
    Uses a patch-based approach to handle high-resolution images efficiently.
    
    Args:
        in_channels (int): Number of input channels, must be 6
        height (int): Height of the input feature maps
        width (int): Width of the input feature maps
        embed_dim (int): Embedding dimension for attention mechanism
        num_heads (int, optional): Number of attention heads. Default: 4
        dropout (float, optional): Dropout rate. Default: 0.1
        patch_size (int, optional): Size of patches. Default: 32
    """
    def __init__(self, in_channels=6, height=640, width=640, embed_dim=512, num_heads=4, dropout=0.1, patch_size=32):
        super().__init__()
        
        self.in_channels = in_channels
        self.height = height
        self.width = width
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # Calculate number of patches and patch dimensions
        self.num_patches_h = height // patch_size
        self.num_patches_w = width // patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w
        self.patch_dim = patch_size * patch_size
        
        # Instead of projecting the entire spatial dimensions directly,
        # we use patch embedding with convolutions
        self.spatial_to_embed = nn.Sequential(
            nn.Unfold(kernel_size=patch_size, stride=patch_size),  # Extract patches
            nn.Conv1d(self.patch_dim, embed_dim, kernel_size=1)   # Project each patch to embedding
        )
        
        # Projection back from embeddings to patches
        self.embed_to_spatial = nn.Sequential(
            nn.Conv1d(embed_dim, self.patch_dim, kernel_size=1)   # Project embeddings back to patch size
            # Fold operation will be applied in forward pass
        )
        
        # Create the MultiheadAttention module for channel attention
        self.channel_attention = MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Normalization layers
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Create spatial positional encodings
        self.register_buffer("pos_encoding", self._create_positional_encoding())
        
    def _create_positional_encoding(self):
        """
        Create 2D sinusoidal positional encodings for patches.
        
        Returns:
            Tensor of shape [1, 2, num_patches_h, num_patches_w] containing positional encodings
        """
        # Create position indices for patches
        y_positions = torch.arange(self.num_patches_h).float()
        x_positions = torch.arange(self.num_patches_w).float()
        
        # Scale positions to be between 0 and 1
        y_positions = y_positions / self.num_patches_h
        x_positions = x_positions / self.num_patches_w
        
        # Expand to 2D grid
        y_grid = y_positions.unsqueeze(1).expand(-1, self.num_patches_w)  # [H', W']
        x_grid = x_positions.unsqueeze(0).expand(self.num_patches_h, -1)  # [H', W']
        
        # Stack y and x positions into one tensor
        pos_grid = torch.stack([y_grid, x_grid], dim=0)  # [2, H', W']
        
        # Add batch dimension
        pos_grid = pos_grid.unsqueeze(0)  # [1, 2, H', W']
        
        return pos_grid
    
    def apply_positional_encoding(self, x):
        """
        Apply positional encoding to the patched input tensor.
        
        Args:
            x: Input tensor of shape [batch_size, in_channels, num_patches_h, num_patches_w, embed_dim]
            
        Returns:
            Tensor with positional encodings applied
        """
        batch_size = x.shape[0]
        
        # Repeat positional encoding for each example in the batch
        pos_encoding = self.pos_encoding.repeat(batch_size, 1, 1, 1)  # [B, 2, H', W']
        
        # Reshape positional encoding to add to each input channel's patches
        pos_encoding_channels = pos_encoding.repeat(1, self.in_channels // 2, 1, 1)  # [B, in_channels, H', W']
        
        # Reshape x to match positional encoding: [B, C, H', W', E] -> [B, C, H', W']
        x_reshaped = x.mean(dim=-1)  # Average over embedding dimension
        
        # Add positional encoding
        x_with_pos = x_reshaped + 0.1 * pos_encoding_channels
        
        # Reshape back: [B, C, H', W'] -> [B, C, H', W', 1]
        x_with_pos = x_with_pos.unsqueeze(-1)
        
        # Broadcast back to full embedding dimension
        x_with_pos = x_with_pos.expand(-1, -1, -1, -1, x.size(-1))
        
        # Add to original x
        x = x + 0.1 * x_with_pos
        
        return x
        
    def forward(self, x):
        """
        Forward pass applying attention between the 6 channels using patches.
        
        Args:
            x: Input tensor of shape [batch_size, 6, height, width]
                Each channel is a 2D feature map
                
        Returns:
            Tensor with same shape as input with attention applied across channels
        """
        batch_size = x.shape[0]
        
        # Store original input for residual connection
        original_x = x
        
        # Validate input dimensions
        assert x.shape[1] == self.in_channels, f"Expected {self.in_channels} channels, got {x.shape[1]}"
        assert x.shape[2] == self.height, f"Expected height {self.height}, got {x.shape[2]}"
        assert x.shape[3] == self.width, f"Expected width {self.width}, got {x.shape[3]}"
        
        # Process each channel separately to extract and embed patches
        patched_channels = []
        for i in range(self.in_channels):
            # Extract one channel: [B, 1, H, W]
            channel = x[:, i:i+1]
            
            # Extract patches and project to embedding dim
            # Output: [B, embed_dim, num_patches]
            patches = self.spatial_to_embed(channel)
            
            patched_channels.append(patches)
        
        # Stack channels: [B, 6, embed_dim, num_patches]
        patched_x = torch.stack(patched_channels, dim=1)
        
        # Transpose patches dimension: [B, 6, embed_dim, num_patches] -> [B, 6, num_patches, embed_dim]
        patched_x = patched_x.transpose(2, 3)
        
        # Reshape to 2D patch grid for positional encoding
        # [B, 6, num_patches, embed_dim] -> [B, 6, num_patches_h, num_patches_w, embed_dim]
        patched_x = patched_x.view(batch_size, self.in_channels, self.num_patches_h, self.num_patches_w, self.embed_dim)
        
        # Apply positional encoding
        patched_x = self.apply_positional_encoding(patched_x)
        
        # Reshape back to sequence: [B, 6, num_patches_h, num_patches_w, embed_dim] -> [B, 6, num_patches, embed_dim]
        patched_x = patched_x.reshape(batch_size, self.in_channels, self.num_patches, self.embed_dim)
        
        # Average over patches to get channel-level embeddings: [B, 6, embed_dim]
        x_embed = patched_x.mean(dim=2)
        
        # Prepare for attention: [6, B, embed_dim]
        x_attn = x_embed.transpose(0, 1)
        
        # Apply self-attention across channels
        attn_output, attn_weights = self.channel_attention(
            query=x_attn,
            key=x_attn,
            value=x_attn
        )
        
        # Add residual connection and normalize
        x_attn = x_attn + self.dropout(attn_output)
        x_attn = self.norm1(x_attn)
        
        # Transpose back: [6, B, embed_dim] -> [B, 6, embed_dim]
        x_attn = x_attn.transpose(0, 1)
        
        # Expand channel embeddings to all patches
        # [B, 6, embed_dim] -> [B, 6, num_patches, embed_dim]
        x_patched = x_attn.unsqueeze(2).expand(-1, -1, self.num_patches, -1)
        
        # Transpose for embedding to patch projection: [B, 6, num_patches, embed_dim] -> [B, 6, embed_dim, num_patches]
        x_patched = x_patched.transpose(2, 3)
        
        # Process each channel separately to convert from embeddings back to image
        output_channels = []
        for i in range(self.in_channels):
            # Get channel embeddings: [B, embed_dim, num_patches]
            channel_patches = x_patched[:, i]
            
            # Project back to patch space: [B, patch_dim, num_patches]
            spatial_patches = self.embed_to_spatial(channel_patches)
            
            # Fold patches back to image
            # First reshape spatial_patches to match Fold input: [B, patch_dim, num_patches]
            output = F.fold(
                spatial_patches,
                output_size=(self.height, self.width),
                kernel_size=self.patch_size,
                stride=self.patch_size
            )
            
            output_channels.append(output)
        
        # Concatenate channels: [B, 6, H, W]
        output = torch.cat(output_channels, dim=1)
        
        # Add residual connection with scaling to prevent magnitude issues
        output = original_x + 0.1 * output
        
        return output


class MultiheadAttention(nn.Module):
    """
    Implementation of multi-head attention mechanism based on the original code.
    Simplified for clarity.
    """
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        
        # Each head processes a fraction of the embedding dimension
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"
        
        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(self, query, key, value, attn_mask=None):
        """
        Apply multi-head attention.
        
        Args:
            query: [seq_len, batch_size, embed_dim]
            key: [seq_len, batch_size, embed_dim]
            value: [seq_len, batch_size, embed_dim]
            attn_mask: Optional mask
            
        Returns:
            output: [seq_len, batch_size, embed_dim]
            attention_weights: Attention weights
        """
        seq_len, batch_size, embed_dim = query.size()
        assert embed_dim == self.embed_dim
        
        # Linear projections
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        
        # Reshape for multi-head attention
        # [seq_len, batch_size, embed_dim] -> [seq_len, batch_size*num_heads, head_dim]
        q = q.contiguous().view(seq_len, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.contiguous().view(-1, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.contiguous().view(-1, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        
        # Compute attention scores
        # [batch_size*num_heads, seq_len, head_dim] x [batch_size*num_heads, head_dim, seq_len]
        # -> [batch_size*num_heads, seq_len, seq_len]
        attn_weights = torch.bmm(q, k.transpose(1, 2))
        
        # Apply scaling
        attn_weights = attn_weights / (self.head_dim ** 0.5)
        
        # Apply mask if provided
        if attn_mask is not None:
            attn_weights = attn_weights + attn_mask
            
        # Softmax normalization
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout_layer(attn_weights)
        
        # Apply attention weights to values
        # [batch_size*num_heads, seq_len, seq_len] x [batch_size*num_heads, seq_len, head_dim]
        # -> [batch_size*num_heads, seq_len, head_dim]
        output = torch.bmm(attn_weights, v)
        
        # Reshape back
        # [batch_size*num_heads, seq_len, head_dim] -> [seq_len, batch_size, embed_dim]
        output = output.transpose(0, 1).contiguous().view(seq_len, batch_size, embed_dim)
        
        # Final linear projection
        output = self.out_proj(output)
        
        return output, attn_weights.view(batch_size, self.num_heads, seq_len, -1)