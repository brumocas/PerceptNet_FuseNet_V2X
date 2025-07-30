import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseFeatureExtractor(nn.Module):
    """
    Simplified version closer to your original sparse extractor style
    Input: (B, 1, H, W) -> Output: (B, num_features, H, W)
    """
    def __init__(self, num_features=1, kernel_size=3, depth=5):
        super(SparseFeatureExtractor, self).__init__()
        
        self.num_features = num_features
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.depth = depth
        
        # Build encoder channels: 1 -> 32 -> 64 -> 128 -> 256
        enc_channels = [1] + [32 * (2**i) for i in range(depth)]
        
        # Build decoder channels: 256 -> 128 -> 64 -> 32 -> num_features
        dec_channels = enc_channels[::-1][:-1] + [num_features]
        
        # Encoder layers
        self.enc_convs = nn.ModuleList()
        self.enc_bns = nn.ModuleList()
        
        for i in range(depth):
            self.enc_convs.append(nn.Conv2d(enc_channels[i], enc_channels[i+1], kernel_size, padding=self.padding))
            self.enc_bns.append(nn.BatchNorm2d(enc_channels[i+1]))
        
        # Decoder layers (with skip connection channels)
        self.dec_convs = nn.ModuleList()
        self.dec_bns = nn.ModuleList()
        
        for i in range(depth):
            # Skip connections double the input channels (except first decoder layer)
            in_ch = dec_channels[i] + (enc_channels[-(i+1)] if i > 0 else 0)
            out_ch = dec_channels[i+1]
            
            self.dec_convs.append(nn.Conv2d(in_ch, out_ch, kernel_size, padding=self.padding))
            self.dec_bns.append(nn.BatchNorm2d(out_ch))
        
        #print(f"Encoder channels: {' -> '.join(map(str, enc_channels))}")
        #print(f"Decoder channels: {' -> '.join(map(str, dec_channels))}")
        
    def forward(self, x):
        """
        Args:
            x: Input tensor (B, 1, H, W)
        Returns:
            features: Feature tensor (B, num_features, H, W)
        """
        # Create initial binary mask for non-zero locations
        current_mask = (x != 0).float()  # (B, 1, H, W)
        current_x = x
        
        # Store encoder features and masks for skip connections
        encoder_features = []
        encoder_masks = []
        
        # Encoder path
        for i, (conv, bn) in enumerate(zip(self.enc_convs, self.enc_bns)):
            # Apply convolution only on masked regions
            current_x = conv(current_x * current_mask)
            current_x = F.relu(bn(current_x))
            
            # Update mask - dilate to include convolution receptive field
            current_mask = F.max_pool2d(
                current_mask, 
                kernel_size=self.kernel_size,
                stride=1, 
                padding=self.padding
            )
            
            # Update mask based on actual activations
            activation_mask = (torch.abs(current_x).sum(dim=1, keepdim=True) > 0).float()
            current_mask = current_mask * activation_mask
            
            # Apply mask to current layer output
            current_x = current_x * current_mask
            
            # Store for skip connections (except the last encoder layer)
            if i < len(self.enc_convs) - 1:
                encoder_features.append(current_x)
                encoder_masks.append(current_mask)
            
            # Downsample for next encoder layer (except last)
            if i < len(self.enc_convs) - 1:
                current_x = F.max_pool2d(current_x, 2)
                current_mask = F.max_pool2d(current_mask, 2)
        
        # Decoder path
        for i, (conv, bn) in enumerate(zip(self.dec_convs, self.dec_bns)):
            # Upsample (except for first decoder layer)
            if i > 0:
                target_size = encoder_features[-(i)].shape[2:]
                current_x = F.interpolate(current_x, size=target_size, mode='bilinear', align_corners=False)
                current_mask = F.interpolate(current_mask, size=target_size, mode='nearest')
                
                # Skip connection
                skip_features = encoder_features[-(i)]
                skip_mask = encoder_masks[-(i)]
                
                current_x = torch.cat([current_x, skip_features], dim=1)
                current_mask = current_mask * skip_mask  # Combine masks
            
            # Apply convolution only on masked regions
            current_x = conv(current_x * current_mask)
            current_x = F.relu(bn(current_x)) if i < len(self.dec_convs) - 1 else bn(current_x)  # No ReLU on final layer
            
            # Update mask - dilate to include convolution receptive field
            current_mask = F.max_pool2d(
                current_mask, 
                kernel_size=self.kernel_size,
                stride=1, 
                padding=self.padding
            )
            
            # Apply mask to current layer output
            current_x = current_x * current_mask
        
        # Final upsampling to match input size
        if current_x.shape[2:] != x.shape[2:]:
            current_x = F.interpolate(current_x, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        return current_x
