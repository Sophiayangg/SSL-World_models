"""World model: denoising reconstruction encoder with agent keypoints, and a residual action predictor.

z = [global CNN features | KP_SCALE * keypoint (x, y) for each of the 3 frames]

Global encoder: CoordConv input (x/y maps), an 8x8 final grid so a tiny agent is not averaged away, and
spatial-softmax features. Keypoint net: runs on each frame separately and outputs K spatial-softmax points. A
foreground decoder must redraw the agent dot map of that frame from Gaussian blobs at those points, so the points
are pulled onto the agent and its coordinates end up directly (linearly) in z. Frame-to-frame differences of those
dims give velocity, and KP_SCALE makes the agent dominate squared-distance comparisons (planning).

Predictor: residual MLP (hidden 512, GELU) with LayerNorm on its input and action normalization inside.
Only the encoder + predictor (WorldModel) are exported; the decoders are used in training only.
"""
import torch
from torch import nn

BATCH, HIST, SIZE, SKIP, HORIZON, ACTION_DIM = 64, 3, 64, 5, 5, 2
K = 4            # keypoints per frame
KP_SCALE = 4.    # coordinates are in [-1, 1]; scaled so they carry weight next to the global features
KP_DIMS = HIST * K * 2


def block(cin, cout, stride):
    return [nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.GELU()]


class SpatialSoftmax(nn.Module):
    def __init__(self, channels, size):
        super().__init__()
        lin = torch.linspace(-1, 1, size)
        ys, xs = torch.meshgrid(lin, lin, indexing='ij')
        self.register_buffer('grid', torch.stack([xs.flatten(), ys.flatten()], 1))  # [HW, 2]
        self.temperature = nn.Parameter(torch.ones(1))
        self.channels = channels

    def forward(self, x):
        b, c, h, w = x.shape
        attn = torch.softmax(x.reshape(b, c, h * w) / self.temperature, -1)
        return (attn @ self.grid).reshape(b, c * 2)


class GlobalEncoder(nn.Module):
    """3 frames -> global CNN features."""
    def __init__(self, dim, width=32, keypoints=32):
        super().__init__()
        lin = torch.linspace(-1, 1, SIZE)
        ys, xs = torch.meshgrid(lin, lin, indexing='ij')
        self.register_buffer('coords', torch.stack([xs, ys])[None])  # [1, 2, 64, 64]
        w = width
        self.trunk = nn.Sequential(*block(HIST * 3 + 2, w, 2),                           # 64 -> 32
                                   *block(w, 2 * w, 2),                                  # 32 -> 16
                                   *block(2 * w, 4 * w, 1))
        self.keypoints = nn.Conv2d(4 * w, keypoints, 1)
        self.softmax = SpatialSoftmax(keypoints, 16)
        self.down = nn.Sequential(*block(4 * w, 4 * w, 2))                               # 16 -> 8
        self.project = nn.Linear(4 * w * 64 + 2 * keypoints, dim)

    def forward(self, frames):
        # Official inputs are RGB in [0,1], NOT ImageNet-normalized.
        b = frames.shape[0]
        x = frames.reshape(b, HIST * 3, SIZE, SIZE) - .5
        x = torch.cat([x, self.coords.expand(b, -1, -1, -1)], 1)
        h = self.trunk(x)
        kp = self.softmax(self.keypoints(h))
        return self.project(torch.cat([self.down(h).flatten(1), kp], 1))


class KeypointNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        lin = torch.linspace(-1, 1, SIZE)
        ys, xs = torch.meshgrid(lin, lin, indexing='ij')
        self.register_buffer('coords', torch.stack([xs, ys])[None])
        self.net = nn.Sequential(*block(5, width, 2), *block(width, width, 1), nn.Conv2d(width, K, 1))  # 32x32
        self.softmax = SpatialSoftmax(K, SIZE // 2)

    def forward(self, frames):                         # [N, 3, 64, 64] -> [N, K, 2] in [-1, 1]
        x = torch.cat([frames - .5, self.coords.expand(len(frames), -1, -1, -1)], 1)
        return self.softmax(self.net(x)).reshape(len(frames), K, 2)


class Encoder(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.glob = GlobalEncoder(dim - KP_DIMS)
        self.kp = KeypointNet()

    def forward(self, frames):                         # [B, 3, 3, 64, 64] -> [B, dim]
        b = frames.shape[0]
        kp = self.kp(frames.reshape(b * HIST, 3, SIZE, SIZE)).reshape(b, KP_DIMS)
        return torch.cat([self.glob(frames), KP_SCALE * kp], 1)


def keypoints_of(z):
    """Inverse of the packing above: z [..., dim] -> [N, K, 2] per frame (N = prod(batch) * HIST)."""
    return (z[..., -KP_DIMS:] / KP_SCALE).reshape(-1, K, 2)


class Predictor(nn.Module):
    def __init__(self, dim=256, hidden=512):
        super().__init__()
        self.register_buffer('action_mean', torch.zeros(ACTION_DIM))
        self.register_buffer('action_std', torch.ones(ACTION_DIM))
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(nn.Linear(dim + SKIP * ACTION_DIM, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, actions):
        a = ((actions.reshape(-1, SKIP, ACTION_DIM) - self.action_mean) / self.action_std).flatten(1)
        return z + self.net(torch.cat([self.norm(z), a], -1))


class ImageDecoder(nn.Module):
    """z -> the 3-frame window (training only)."""
    def __init__(self, dim=256, width=32):
        super().__init__()
        w = width
        self.project = nn.Sequential(nn.Linear(dim, 4 * w * 64), nn.Unflatten(1, (4 * w, 8, 8)))
        layers = []
        for cin, cout in ((4 * w, 2 * w), (2 * w, w), (w, w // 2)):                    # 8 -> 16 -> 32 -> 64
            layers += [nn.Upsample(scale_factor=2, mode='nearest'), *block(cin, cout, 1)]
        layers += [nn.Conv2d(w // 2, HIST * 3, 3, padding=1)]
        self.output = nn.Sequential(*layers)

    def forward(self, z):
        return self.output(self.project(z)).reshape(z.shape[0], HIST, 3, SIZE, SIZE) + .5


class ForegroundDecoder(nn.Module):
    """Keypoints -> agent dot-map logits [N, 1, 32, 32], rendered from narrow + broad Gaussians (broad = gradient
    signal even when a point starts far from the agent). Training only."""
    def __init__(self, width=32):
        super().__init__()
        lin = torch.linspace(-1, 1, SIZE // 2)
        ys, xs = torch.meshgrid(lin, lin, indexing='ij')
        self.register_buffer('grid', torch.stack([xs, ys], -1).reshape(1, 1, -1, 2))
        self.net = nn.Sequential(nn.Conv2d(2 * K, width, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, kp):
        d2 = (self.grid - kp[:, :, None]).square().sum(-1)             # [N, K, HW]
        maps = torch.cat([torch.exp(-d2 / (2 * .06 ** 2)), torch.exp(-d2 / (2 * .3 ** 2))], 1)
        return self.net(maps.reshape(len(kp), 2 * K, SIZE // 2, SIZE // 2))


class Decoders(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.image = ImageDecoder(dim)
        self.fg = ForegroundDecoder()

    def forward(self, z):
        return self.image(z)


class WorldModel(nn.Module):
    """Encoder + predictor: frames [B,3,3,64,64] + actions [B,5,10] -> z [B,6,256]."""
    def __init__(self, dim=256):
        super().__init__()
        self.encoder = Encoder(dim)
        self.predictor = Predictor(dim)

    def rollout(self, z, actions):
        out = [z]
        for k in range(HORIZON):
            z = self.predictor(z, actions[:, k])
            out.append(z)
        return torch.stack(out, 1)

    def forward(self, frames, actions):
        return self.rollout(self.encoder(frames), actions)
