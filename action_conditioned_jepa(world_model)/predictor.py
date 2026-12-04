import torch
import torch.nn as nn


class Predictor(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, embed_dim)
        )

    def forward(self, z, action):
        x = torch.cat([z, action], dim=-1)

        return z + self.network(x)


if __name__ == "__main__":
    predictor = Predictor()

    z = torch.randn(2, 256)
    action = torch.randn(2, 256)

    predicted = predictor(z, action)

    print("Current embedding:", z.shape)
    print("Action embedding:", action.shape)
    print("Predicted embedding:", predicted.shape)