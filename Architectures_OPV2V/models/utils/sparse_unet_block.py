import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List

# ==============================================================================
# CORE SPARSE CONVOLUTION COMPONENTS
# ==============================================================================

class SparseConv2d(nn.Module):
    """
    Sparse 2D Convolution Layer
    
    Only performs convolution operations on non-zero pixels, making it highly
    efficient for sparse data while maintaining spatial relationships.
    
    Key Features:
    - Automatic mask generation from non-zero pixels
    - Efficient processing (skips zero regions)
    - Proper mask propagation through network layers
    - Maintains spatial structure for object recognition
    """
    
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int, 
                 kernel_size: int = 3, 
                 stride: int = 1, 
                 padding: int = 1, 
                 bias: bool = True, 
                 dilation: int = 1, 
                 groups: int = 1, 
                 threshold: float = 1e-6):
        super().__init__()
        
        # Store layer configuration
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.threshold = threshold  # Minimum value to consider as "active"
        
        # Standard convolution layer (does the actual computation)
        self.conv = nn.Conv2d(
            in_channels=in_channels, 
            out_channels=out_channels, 
            kernel_size=kernel_size,
            stride=stride, 
            padding=padding, 
            dilation=dilation, 
            groups=groups, 
            bias=bias
        )
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with sparse processing
        
        Args:
            x: Input tensor (B, C, H, W)
            mask: Binary mask indicating active pixels (B, 1, H, W)
                 If None, automatically computed from non-zero pixels
            
        Returns:
            output: Convolved features (B, out_channels, H', W')
            output_mask: Updated mask for next layer (B, 1, H', W')
        """
        # Step 1: Create or use provided mask
        if mask is None:
            mask = self._create_mask_from_input(x)
        
        # Step 2: Apply convolution only to active regions
        masked_input = x * mask
        convolved_output = self.conv(masked_input)
        
        # Step 3: Compute output mask (which pixels are valid after convolution)
        output_mask = self._compute_output_mask(mask, convolved_output.shape[2:])
        
        # Step 4: Zero out invalid regions in output
        final_output = convolved_output * output_mask
        
        return final_output, output_mask
    
    def _create_mask_from_input(self, x: torch.Tensor) -> torch.Tensor:
        """Create binary mask from input tensor (1 where non-zero, 0 elsewhere)"""
        return (torch.abs(x).sum(dim=1, keepdim=True) > self.threshold).float()
    
    def _compute_output_mask(self, input_mask: torch.Tensor, output_shape: Tuple[int, int]) -> torch.Tensor:
        """
        Compute which output pixels are valid based on input mask and receptive field
        
        Logic: An output pixel is valid if ANY input pixel in its receptive field was active
        """
        # Ensure kernel_size is a tuple
        kernel_size = self.kernel_size
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        
        # Dilate mask to cover receptive field of each output pixel
        dilated_mask = F.max_pool2d(
            input_mask, 
            kernel_size=kernel_size, 
            stride=1,  # Always 1 for dilation step
            padding=self.padding,
            dilation=self.dilation
        )
        
        # Handle downsampling if stride > 1
        if self.stride > 1:
            stride_h, stride_w = (self.stride, self.stride) if isinstance(self.stride, int) else self.stride
            dilated_mask = dilated_mask[:, :, ::stride_h, ::stride_w]
        
        # Ensure mask matches output size (handle any size mismatches)
        if dilated_mask.shape[2:] != output_shape:
            dilated_mask = F.interpolate(dilated_mask, size=output_shape, mode='nearest')
        
        return (dilated_mask > 0).float()


class SparseMaxPool2d(nn.Module):
    """
    Sparse Max Pooling Layer
    
    Applies max pooling while properly maintaining mask information.
    Both data and mask are pooled to track active regions.
    """
    
    def __init__(self, kernel_size: int = 2, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply max pooling to both features and mask
        
        Args:
            x: Input features (B, C, H, W)
            mask: Input mask (B, 1, H, W)
            
        Returns:
            pooled_features: Max pooled features (B, C, H//stride, W//stride)
            pooled_mask: Max pooled mask (B, 1, H//stride, W//stride)
        """
        # Pool features (only from active regions)
        pooled_features = F.max_pool2d(
            x * mask, 
            kernel_size=self.kernel_size, 
            stride=self.stride, 
            padding=self.padding
        )
        
        # Pool mask (preserve active regions)
        pooled_mask = F.max_pool2d(
            mask, 
            kernel_size=self.kernel_size, 
            stride=self.stride, 
            padding=self.padding
        )
        
        return pooled_features, pooled_mask


class SparseTransposeConv2d(nn.Module):
    """
    Sparse Transpose Convolution Layer
    
    Upsamples features while maintaining sparse mask information.
    Used in the decoder path of the U-Net for increasing spatial resolution.
    """
    
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int, 
                 kernel_size: int = 2, 
                 stride: int = 2, 
                 padding: int = 0, 
                 bias: bool = True):
        super().__init__()
        
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels=in_channels, 
            out_channels=out_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            bias=bias
        )
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Upsample features and mask
        
        Args:
            x: Input features (B, C, H, W)
            mask: Input mask (B, 1, H, W)
            
        Returns:
            upsampled_features: Upsampled features (B, out_channels, H*stride, W*stride)
            upsampled_mask: Upsampled mask (B, 1, H*stride, W*stride)
        """
        # Upsample features using transpose convolution
        upsampled_features = self.conv_transpose(x * mask)
        
        # Upsample mask using nearest neighbor interpolation
        scale_factor = self.conv_transpose.stride
        if isinstance(scale_factor, int):
            scale_factor = (scale_factor, scale_factor)
        
        upsampled_mask = F.interpolate(
            mask, 
            scale_factor=scale_factor, 
            mode='nearest'
        )
        
        # Ensure mask and features have matching dimensions
        if upsampled_mask.shape[2:] != upsampled_features.shape[2:]:
            upsampled_mask = F.interpolate(
                upsampled_mask, 
                size=upsampled_features.shape[2:], 
                mode='nearest'
            )
        
        # Apply mask to upsampled features
        masked_features = upsampled_features * upsampled_mask
        
        return masked_features, upsampled_mask


# ==============================================================================
# SPARSE U-NET BUILDING BLOCKS
# ==============================================================================

class SparseDoubleConv(nn.Module):
    """
    Double Convolution Block (Standard U-Net Component)
    
    Applies two consecutive sparse convolutions with batch normalization
    and ReLU activation. This is the fundamental building block of U-Net.
    
    Architecture: Conv -> BN -> ReLU -> Conv -> BN -> ReLU
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        # First convolution path
        self.conv1 = SparseConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        # Second convolution path
        self.conv2 = SparseConv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply double convolution with sparse processing
        
        Args:
            x: Input features (B, in_channels, H, W)
            mask: Input mask (B, 1, H, W)
            
        Returns:
            processed_features: Output features (B, out_channels, H, W)
            updated_mask: Updated mask (B, 1, H, W)
        """
        # First convolution block
        x, mask = self.conv1(x, mask)
        x = self.relu1(self.bn1(x))
        
        # Second convolution block
        x, mask = self.conv2(x, mask)
        x = self.relu2(self.bn2(x))
        
        return x, mask


class SparseDown(nn.Module):
    """
    Downsampling Block (Encoder Component)
    
    Combines max pooling (for downsampling) with double convolution.
    Used in the encoder path to progressively reduce spatial resolution
    while increasing feature depth.
    
    Architecture: MaxPool2D -> DoubleConv
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        self.pool = SparseMaxPool2d(kernel_size=2, stride=2)
        self.conv = SparseDoubleConv(in_channels, out_channels)
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Downsample and process features
        
        Args:
            x: Input features (B, in_channels, H, W)
            mask: Input mask (B, 1, H, W)
            
        Returns:
            downsampled_features: Processed features (B, out_channels, H//2, W//2)
            downsampled_mask: Updated mask (B, 1, H//2, W//2)
        """
        # Step 1: Downsample using sparse max pooling
        x, mask = self.pool(x, mask)
        
        # Step 2: Process with double convolution
        x, mask = self.conv(x, mask)
        
        return x, mask


class SparseUp(nn.Module):
    """
    Upsampling Block (Decoder Component)
    
    Combines transpose convolution (for upsampling) with skip connections
    and double convolution. Used in the decoder path to progressively
    increase spatial resolution while incorporating skip connections.
    
    Architecture: TransposeConv -> Concatenate(skip) -> DoubleConv
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        # Upsample to half the input channels (the other half comes from skip connection)
        self.up = SparseTransposeConv2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        
        # Process concatenated features (upsampled + skip connection)
        self.conv = SparseDoubleConv(in_channels, out_channels)
        
    def forward(self, 
                x: torch.Tensor, 
                mask: torch.Tensor, 
                skip_x: torch.Tensor, 
                skip_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Upsample and fuse with skip connection
        
        Args:
            x: Input features from deeper layer (B, in_channels, H, W)
            mask: Input mask from deeper layer (B, 1, H, W)
            skip_x: Skip connection features from encoder (B, in_channels//2, H*2, W*2)
            skip_mask: Skip connection mask from encoder (B, 1, H*2, W*2)
            
        Returns:
            fused_features: Output features (B, out_channels, H*2, W*2)
            combined_mask: Combined mask (B, 1, H*2, W*2)
        """
        # Step 1: Upsample current features
        x, mask = self.up(x, mask)
        
        # Step 2: Handle any size mismatches between upsampled and skip features
        if x.shape != skip_x.shape:
            x = F.interpolate(x, size=skip_x.shape[2:], mode='bilinear', align_corners=False)
            mask = F.interpolate(mask, size=skip_mask.shape[2:], mode='nearest')
        
        # Step 3: Combine masks (pixel is active if either input is active)
        combined_mask = torch.clamp(mask + skip_mask, 0, 1)
        
        # Step 4: Concatenate skip connection with upsampled features
        concatenated_features = torch.cat([skip_x, x], dim=1)
        
        # Step 5: Process combined features with double convolution
        final_features, final_mask = self.conv(concatenated_features, combined_mask)
        
        return final_features, final_mask


# ==============================================================================
# MAIN SPARSE U-NET ARCHITECTURE
# ==============================================================================

class SparseUNet(nn.Module):
    """
    Sparse U-Net for Efficient Feature Extraction from Sparse Data
    
    A U-Net architecture optimized for sparse input data (e.g., images with many
    zero pixels). Only performs computations on non-zero regions while maintaining
    spatial understanding necessary for object recognition.
    
    Perfect for:
    - Sparse images with missing pixels (e.g., partial car views)
    - Multi-view feature extraction for BEV projection
    - Memory and computation efficient processing
    
    Architecture:
        Input [B,1,H,W] 
            ↓ Initial Conv (1→features[0])
            ↓ Down Block 1 (features[0]→features[1])
            ↓ Down Block 2 (features[1]→features[2])
            ↓ ... (more levels based on features list)
            ↓ Bottleneck (deepest features)
            ↑ Up Block 1 (with skip connections)
            ↑ Up Block 2 (with skip connections)
            ↑ ... (symmetric to encoder)
            ↑ Final Conv (features[0]→out_channels)
        Output [B,out_channels,H,W]
    """
    
    def __init__(self, 
                 in_channels: int = 1, 
                 out_channels: int = 1, 
                 features: List[int] = [16, 32, 64, 128]):
        super().__init__()
        
        # Store network configuration
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features
        self.num_levels = len(features)
        
        # Build network components
        self._build_encoder()
        self._build_decoder()
        
    def _build_encoder(self):
        """Build the encoder (downsampling) path of the U-Net"""
        # Initial convolution: input channels → first feature level
        self.initial_conv = SparseDoubleConv(self.in_channels, self.features[0])
        
        # Downsampling blocks: each level increases channels and decreases resolution
        self.down_blocks = nn.ModuleList()
        for i in range(len(self.features) - 1):
            self.down_blocks.append(
                SparseDown(self.features[i], self.features[i + 1])
            )
            
    def _build_decoder(self):
        """Build the decoder (upsampling) path of the U-Net"""
        # Upsampling blocks: each level decreases channels and increases resolution
        self.up_blocks = nn.ModuleList()
        for i in range(len(self.features) - 1, 0, -1):
            self.up_blocks.append(
                SparseUp(self.features[i], self.features[i - 1])
            )
        
        # Final convolution: first feature level → output channels
        self.final_conv = SparseConv2d(self.features[0], self.out_channels, kernel_size=1, padding=0)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Sparse U-Net
        
        Args:
            x: Input tensor (B, in_channels, H, W) - can be very sparse
            
        Returns:
            Output tensor (B, out_channels, H, W) - same spatial size, learned features
        """
        # Step 1: Initialize processing
        initial_mask = self._create_initial_mask(x)
        
        # Step 2: Encoder path (downsampling + feature extraction)
        encoded_features, skip_connections, skip_masks = self._encode(x, initial_mask)
        
        # Step 3: Decoder path (upsampling + skip connection fusion)
        decoded_features = self._decode(encoded_features, skip_connections, skip_masks)
        
        return decoded_features
    
    def _create_initial_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Create binary mask identifying non-zero pixels in input"""
        return (torch.abs(x).sum(dim=1, keepdim=True) > 1e-6).float()
    
    def _encode(self, 
                x: torch.Tensor, 
                mask: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Encoder forward pass
        
        Returns:
            bottleneck_features: Deepest level features
            skip_connections: List of features for skip connections
            skip_masks: List of masks for skip connections
        """
        skip_connections = []
        skip_masks = []
        
        # Initial convolution
        x, mask = self.initial_conv(x, mask)
        skip_connections.append(x)
        skip_masks.append(mask)
        
        # Progressive downsampling
        for down_block in self.down_blocks:
            x, mask = down_block(x, mask)
            skip_connections.append(x)
            skip_masks.append(mask)
        
        # Remove bottleneck from skip connections (it's used directly)
        bottleneck_features = skip_connections.pop()
        skip_masks.pop()
        
        return bottleneck_features, skip_connections, skip_masks
    
    def _decode(self, 
                bottleneck_features: torch.Tensor,
                skip_connections: List[torch.Tensor], 
                skip_masks: List[torch.Tensor]) -> torch.Tensor:
        """
        Decoder forward pass
        
        Args:
            bottleneck_features: Features from the deepest encoder level
            skip_connections: Features from encoder levels (reversed order)
            skip_masks: Corresponding masks (reversed order)
            
        Returns:
            final_features: Output features at original spatial resolution
        """
        # Start with bottleneck features
        x = bottleneck_features
        # Create mask for bottleneck (all pixels that made it this far are valid)
        mask = torch.ones_like(x[:, :1])  # Shape (B, 1, H_small, W_small)
        
        # Progressive upsampling with skip connections
        for up_block in self.up_blocks:
            skip_x = skip_connections.pop()
            skip_mask = skip_masks.pop()
            x, mask = up_block(x, mask, skip_x, skip_mask)
        
        # Final convolution to output channels
        final_features, _ = self.final_conv(x, mask)
        
        return final_features
    