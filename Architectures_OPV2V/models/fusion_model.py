import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils.channel_attention_block import FusionTransformer
from models.utils.feature_extractor_block import FeatureExtractor


class FusionModel(nn.Module):
    def __init__(self):
        super(FusionModel, self).__init__()
        # Feature Extractor
        self.feature_extractor = FeatureExtractor(in_channels=4)
        # Fusion Transformer
        self.transformer = FusionTransformer(in_channels=6, embed_dim=256, patch_size=16, n_head=8, n_layers=4, image_size=800)
        
    def forward(self, x):
        # Extract features
        x = self.feature_extractor(x)
        # Pass through the attention block
        x = self.transformer(x)
        return x
    

# ----------------- Usage -----------------
if __name__ == "__main__":
    model = FusionModel()
    input_tensor = torch.randn(2, 6, 800, 800)  # batch of 2
    output = model(input_tensor)
    print("Output shape:", output.shape)  # expect [2, 6, 800, 800]

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters: {num_params/1e6} (M)")