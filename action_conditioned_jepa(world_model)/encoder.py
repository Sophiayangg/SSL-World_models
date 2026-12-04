import torch
import torch.nn as nn


class ViTEncoder(nn.Module):
    """[B, 3, 3, 64, 64] stacked RGB frames in [0, 1] -> [B, out_dim].

    Readout: every patch token is reduced to `readout_dim` channels and the 64 tokens are flattened and projected.
    Unlike mean-pooling, this keeps *where* things are (the agent is a 2-3 px dot that sits in one patch), and,
    because nothing normalizes the output, the embedding scale is free for VCReg to set. (With LayerNorm followed
    by mean-pooling, ||z|| <= sqrt(embed_dim) * gamma, which is exactly what std 1 in every dimension needs.)
    """

    def __init__(
        self,
        image_size=64,
        patch_size=8,
        embed_dim=256,
        num_heads=8,
        depth=4,
        readout_dim=32,
        out_dim=256,
        in_frames=3,
    ):
        super().__init__()

        num_patches = (image_size // patch_size) ** 2
        self.out_dim = out_dim

        # Patch embedding for three stacked RGB frames
        self.patch_embed = nn.Conv2d(
            in_channels=3 * in_frames,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Positional embeddings
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, embed_dim)
        )

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer encoder (no dropout: the export must be deterministic, and dropout inflated the variance)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            dropout=0.0
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=depth,
            enable_nested_tensor=False
        )

        self.norm = nn.LayerNorm(embed_dim)

        # Spatial readout (replaces mean-pooling)
        self.reduce = nn.Linear(embed_dim, readout_dim)
        self.proj = nn.Linear(num_patches * readout_dim, out_dim)

    def forward(self, frames):
        B, T, C, H, W = frames.shape

        # Stack three RGB frames into nine channels, centred around zero
        x = frames.reshape(B, T * C, H, W) - 0.5

        # Patch embeddings
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        # Add positional information
        x = x + self.pos_embed

        # Self-attention
        x = self.transformer(x)
        x = self.norm(x)

        # Per-token reduction, then flatten all tokens in spatial order and project
        return self.proj(self.reduce(x).flatten(1))


if __name__ == "__main__":
    encoder = ViTEncoder()

    frames = torch.rand(2, 3, 3, 64, 64)
    z = encoder(frames)

    print("Input:", frames.shape)
    print("Embedding:", z.shape)

    params = sum(p.numel() for p in encoder.parameters())

    print("Parameters:", params)
    print("Size (MiB):", params * 4 / 1024**2)
