import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import make_windows
from world_model import WorldModel


def variance_loss(z, eps=1e-4):
    """Hinge on the per-dimension std, halved exactly as stable-pretraining's VCRegLoss does."""
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(1 - std).mean() / 2


def covariance_loss(z):
    N, D = z.shape
    z = z - z.mean(dim=0)
    cov = (z.T @ z) / (N - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return off_diag.pow(2).sum() / D


def info_nce(pred, target, temperature=0.1):
    """Each prediction must pick out its own target among the batch."""
    logits = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T / temperature
    return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))


class JEPA(nn.Module):
    """Action-conditioned JEPA objective.

    All 6 windows of a clip (o[t], o[t+5], ..., o[t+25], each with its 2 past frames) go through the encoder in
    one pass. The predictor rolls out from the first embedding and is pulled toward the others (MSE) and must
    identify its own target in the batch (InfoNCE). VCReg is applied twice:

      * on all B*6 embeddings (rank up to B*6 - 1, so std 1 and decorrelation are jointly feasible for D = 256);
      * on each embedding's deviation from its clip mean. That deviation is exactly what changes over 25 steps,
        i.e. where the agent is. Scene identity (maze vs. two-room) is constant within a clip, so this term cannot
        be satisfied by the 1-bit scene feature the previous model collapsed to.

    Targets come from the same encoder by default (as in the organizers' reference), so z[:, k] is trained in the
    exact space the exported z[:, 0] lives in. `use_ema=True` takes them from an EMA copy instead (for an A/B run);
    VCReg still acts on the online embeddings, and the exported model still uses the online encoder.
    """

    def __init__(
        self,
        world_model=None,
        use_ema=False,
        pred_weight=25.0,
        std_coeff=25.0,
        cov_coeff=1.0,
        nce_weight=1.0,
        temperature=0.1,
    ):
        super().__init__()

        self.world_model = world_model if world_model is not None else WorldModel()
        self.pred_weight, self.std_coeff, self.cov_coeff = pred_weight, std_coeff, cov_coeff
        self.nce_weight, self.temperature = nce_weight, temperature

        self.target_encoder = None
        if use_ema:
            self.target_encoder = copy.deepcopy(self.world_model.encoder)
            for param in self.target_encoder.parameters():
                param.requires_grad = False

    def vcreg(self, z):
        var, cov = variance_loss(z), covariance_loss(z)
        return self.std_coeff * var + self.cov_coeff * cov, var, cov

    def forward(self, clip, actions, amp=False):
        """clip float [B, 8, 3, 64, 64] in [0, 1]; actions [B, 5, 10]."""
        windows = make_windows(clip)  # [B, 6, 3, 3, 64, 64]
        B, K = windows.shape[:2]

        with torch.autocast(clip.device.type, dtype=torch.bfloat16, enabled=amp):
            Z = self.world_model.encoder(windows.flatten(0, 1)).view(B, K, -1)
            pred = self.world_model.rollout(Z[:, 0], actions)[:, 1:]

            if self.target_encoder is not None:
                with torch.no_grad():
                    self.target_encoder.eval()
                    target = self.target_encoder(windows[:, 1:].flatten(0, 1)).view(B, K - 1, -1)

        # Losses in float32 (the covariance terms are sensitive to bf16 rounding)
        Z, pred = Z.float(), pred.float()
        target = Z[:, 1:] if self.target_encoder is None else target.float()

        pred_loss = F.mse_loss(pred, target)
        reg, var, cov = self.vcreg(Z.flatten(0, 1))
        reg_t, var_t, cov_t = self.vcreg((Z - Z.mean(1, keepdim=True)).flatten(0, 1))
        nce = torch.stack([
            info_nce(pred[:, k], target[:, k], self.temperature) for k in range(K - 1)
        ]).mean()

        loss = self.pred_weight * pred_loss + reg + reg_t + self.nce_weight * nce

        metrics = {
            "prediction": pred_loss, "variance": var, "covariance": cov,
            "variance_t": var_t, "covariance_t": cov_t, "contrastive": nce,
        }
        outputs = {"Z": Z.detach(), "pred": pred.detach()}
        return loss, {k: v.detach() for k, v in metrics.items()}, outputs

    @torch.no_grad()
    def update_target_encoder(self, momentum=0.996):
        if self.target_encoder is None:
            return
        for online, target in zip(
            self.world_model.encoder.parameters(),
            self.target_encoder.parameters()
        ):
            target.mul_(momentum).add_(online, alpha=1 - momentum)


if __name__ == "__main__":
    model = JEPA()
    clip = torch.rand(8, 8, 3, 64, 64)
    actions = torch.randn(8, 5, 10)
    loss, metrics, _ = model(clip, actions)
    print("Total loss:", loss.item())
    for name, value in metrics.items():
        print(f"{name}: {value.item():.4f}")
    loss.backward()
    print("Backpropagation successful!")
