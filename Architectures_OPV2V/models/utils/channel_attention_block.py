import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ----------- Patch Embedding -----------
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size, image_size):
        super().__init__()
        self.patch_size = patch_size
        self.image_size = image_size
        self.grid_size = image_size // patch_size  # e.g. 800//16=50
        self.num_patches = self.grid_size ** 2

        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        # x: [B, C, H, W]
        x = self.proj(x)  # [B, embed_dim, H/P, W/P]
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, N, C]
        x = x + self.pos_embed  # add positional embedding
        return x, (H, W)

# ----------- Multi-Head Self Attention -----------
class MSA(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop=0.0, resid_pdrop=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)

        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        B, T, C = x.size()

        k = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)
        q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # (B, nh, T, T)
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        y = att @ v  # (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_drop(self.proj(y))
        return y

# ----------- Transformer Block -----------
class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head, mlp_expansion=4, attn_pdrop=0.0, resid_pdrop=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = MSA(n_embd, n_head, attn_pdrop, resid_pdrop)

        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_expansion * n_embd),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_expansion * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

# ----------- Output Block with Upsampling + Skip Connection -----------
class OutputBlock(nn.Module):
    def __init__(self, embed_dim, out_channels, patch_grid_size, patch_size):
        super().__init__()
        self.patch_grid_size = patch_grid_size  # e.g., 50 for 800/16
        self.patch_size = patch_size
        self.out_channels = out_channels

        # Project transformer embedding back to patch space
        self.proj_back = nn.ConvTranspose2d(embed_dim, out_channels,
                                            kernel_size=patch_size,
                                            stride=patch_size)

        # Project original input to match output channels (for skip)
        self.skip_proj = nn.Conv2d(out_channels, out_channels, kernel_size=1)

    def forward(self, x, x_skip):
        # x: [B, N, embed_dim] where N = patch_grid_size^2
        B, N, C = x.shape
        H = W = self.patch_grid_size

        x = x.transpose(1, 2).contiguous().view(B, C, H, W)  # [B, C, H, W]
        x_up = self.proj_back(x)  # upsampled to [B, out_channels, H*patch_size, W*patch_size]

        x_skip_proj = self.skip_proj(x_skip)  # project input for skip

        out = x_up + x_skip_proj  # sum skip connection
        return out

# ----------- Full Fusion Model -----------
class FusionTransformer(nn.Module):
    def __init__(self, in_channels=6, embed_dim=256, patch_size=16, n_head=4, n_layers=1, image_size=800):
        super().__init__()
        self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size, image_size)
        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, n_head) for _ in range(n_layers)
        ])
        self.output_block = OutputBlock(embed_dim, in_channels,
                                        image_size // patch_size,
                                        patch_size)

    def forward(self, x):
        # x: [B, 6, 800, 800]
        x_patch, (H, W) = self.patch_embed(x)  # [B, N, embed_dim]
        x_trans = self.transformer_blocks(x_patch)  # [B, N, embed_dim]
        out = self.output_block(x_trans, x)  # add skip connection
        return out
    
    
# ----------------- Usage -----------------
if __name__ == "__main__":
    model = FusionTransformer()
    input_tensor = torch.randn(2, 6, 800, 800)  # batch of 2
    output = model(input_tensor)
    print("Output shape:", output.shape)  # expect [2, 6, 800, 800]

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters: {num_params/1e6} (M)")

