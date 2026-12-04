import torch
import torch.nn as nn


class ActionEncoder(nn.Module):
    def __init__(self, action_dim=10, embed_dim=256):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(action_dim, 128),
            nn.GELU(),
            nn.Linear(128, embed_dim)
        )

    def forward(self, actions):
        return self.encoder(actions)


if __name__ == "__main__":
    encoder = ActionEncoder()

    actions = torch.randn(2, 5, 10)
    embeddings = encoder(actions)

    print("Actions:", actions.shape)
    print("Embeddings:", embeddings.shape)