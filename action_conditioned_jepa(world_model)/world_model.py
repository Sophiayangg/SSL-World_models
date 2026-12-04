import torch
import torch.nn as nn

from encoder import ViTEncoder
from action_encoder import ActionEncoder
from predictor import Predictor


class WorldModel(nn.Module):
    """The submission contract: (frames [B, 3, 3, 64, 64], actions [B, 5, 10]) -> z [B, 6, D].

    z[:, 0] is the encoder's embedding of the current observation (independent of the actions);
    z[:, k] is rolled out with the residual predictor from z[:, k-1] and actions[:, k-1] only (causal).
    """

    def __init__(self, embed_dim=256, readout_dim=32):
        super().__init__()

        self.encoder = ViTEncoder(out_dim=embed_dim, readout_dim=readout_dim)
        self.action_encoder = ActionEncoder(embed_dim=embed_dim)
        self.predictor = Predictor(embed_dim=embed_dim)

    def rollout(self, z, actions):
        """z [B, D] (current embedding), actions [B, K, 10] -> [B, K + 1, D]."""

        # Encode every action group independently (keeps the rollout causal)
        action_embeddings = self.action_encoder(actions)

        predictions = [z]

        # Autoregressive prediction
        for t in range(actions.shape[1]):
            z = self.predictor(z, action_embeddings[:, t])
            predictions.append(z)

        return torch.stack(predictions, dim=1)

    def forward(self, frames, actions):
        return self.rollout(self.encoder(frames), actions)


if __name__ == "__main__":
    model = WorldModel()

    frames = torch.rand(2, 3, 3, 64, 64)
    actions = torch.randn(2, 5, 10)

    predictions = model(frames, actions)

    print("Frames:", frames.shape)
    print("Actions:", actions.shape)
    print("Predictions:", predictions.shape)

    params = sum(p.numel() for p in model.parameters())

    print("Parameters:", params)
    print("Size (MiB):", params * 4 / 1024**2)
