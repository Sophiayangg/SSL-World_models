""" Inverse dynamics model with a ViT encoder and MLP predictor trained on lr=1e-3, 30000 steps, inv_warmup=3000 and inv_weight=1.5

    python train_inv.py --corpus corpus --out inv.onnx                     # ViT encoder, inverse dynamics on
    
Encoder (--encoder vit, the default): the HIST frames are stacked on channels, cut into --patch x --patch patches, and
passed through a small pre-norm transformer with a learned [CLS] token; the [CLS] output is projected to D=256.
LayerNorm only, so every sample is encoded independently (the evaluator needs that). Attention is written with plain
matmul/softmax so the ONNX export is dependable.

Inverse dynamics (both parts are on whenever --inv-weight > 0; a small head is trained and then removed before export):
  1. REAL part   : the head sees the encoder's embeddings of two neighbouring real frames (t+5k, t+5k+5) and must
                   predict the 5 actions in between. Weight --inv-weight. Trains the head and the ENCODER.
  2. PREDICTOR part : a one-step prediction from the real z_k and the real action must decode back to that action under
                   a FROZEN copy of the head. The head only ever learned from real pairs, so the predictor cannot pass by
                   stamping an action code on its output. Weight --inv-pred-weight, ramped up over --inv-warmup steps
                   while the head is still poor. Trains the PREDICTOR only.
Ablations: --inv-pred-weight 0 = real part only; --inv-weight 0 = no inverse dynamics at all.

Splits and reports: episodes are split into train / validation / test (--val-frac and --test-frac, default 0.1 each,
chosen with --split-seed so every run sees the same split). Every --eval-every steps the script prints local metrics on a
fixed sample of TRAIN windows and of VALIDATION windows; after training it prints train / val / TEST once and saves
everything to <out>.report.json. 
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightning as pl
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call  # NEW

import stable_pretraining as spt
from stable_pretraining.backbone import MLP
from stable_pretraining.losses.utils import VCRegLoss

sys.path.insert(0, str(Path(__file__).parent))
import corpus_loader  # noqa: E402
from evaluate import ACTION_DIM, BATCH, HIST, HORIZON, SIZE, SKIP  # noqa: E402

OPSET = 17
SPAN_BACK, SPAN_FWD = (HIST - 1) * SKIP, HORIZON * SKIP


class CNNEncoder(nn.Module):
    """Their encoder. [B, HIST, 3, 64, 64] in [0, 1] -> [B, dim]. GroupNorm, so each sample is encoded independently."""

    def __init__(self, dim=256, width=32):
        super().__init__()
        chans = [HIST * 3, width, 2 * width, 4 * width, 4 * width]
        layers = []
        for cin, cout in zip(chans[:-1], chans[1:]):  # 64 -> 32 -> 16 -> 8 -> 4
            layers += [nn.Conv2d(cin, cout, 4, stride=2, padding=1), nn.GroupNorm(8, cout), nn.GELU()]
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(chans[-1] * (SIZE // 16) ** 2, dim)

    def forward(self, frames):
        b = frames.shape[0]
        x = frames.reshape(b, HIST * 3, SIZE, SIZE) - 0.5
        return self.proj(self.conv(x).flatten(1))


class Block(nn.Module):  
    """Pre-norm transformer block (matmul + softmax: exports to ONNX)."""

    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def forward(self, x):  # [B, N, C]
        b, n, c = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        att = ((q @ k.transpose(-2, -1)) * (c // self.heads) ** -0.5).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(self.n2(x))


class ViTEncoder(nn.Module):  # NEW
    """[B, HIST, 3, 64, 64] in [0, 1] -> [B, dim]. Patchify -> transformer -> [CLS] -> linear. LayerNorm only."""

    def __init__(self, dim=256, width=192, depth=4, heads=3, patch=8):
        super().__init__()
        n_tok = (SIZE // patch) ** 2
        self.patchify = nn.Conv2d(HIST * 3, width, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.pos = nn.Parameter(torch.zeros(1, n_tok + 1, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.Sequential(*[Block(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, dim)

    def forward(self, frames):
        b = frames.shape[0]
        x = self.patchify(frames.reshape(b, HIST * 3, SIZE, SIZE) - 0.5).flatten(2).transpose(1, 2)  # [B, N, width]
        x = torch.cat([self.cls.expand(b, -1, -1), x], 1) + self.pos
        return self.proj(self.norm(self.blocks(x)[:, 0]))


class Predictor(nn.Module):
    """Residual one-step dynamics in latent space: z, a -> z + MLP([z, a])."""

    def __init__(self, dim=256, hidden=512):
        super().__init__()
        self.mlp = MLP(dim + ACTION_DIM * SKIP, [hidden, hidden, dim], activation_layer=nn.GELU)

    def forward(self, z, a):
        return z + self.mlp(torch.cat([z, a], -1))


class WorldModel(nn.Module):
    """ (frames [B, HIST, 3, 64, 64], actions [B, HORIZON, 2*SKIP]) -> z [B, HORIZON+1, D]."""

    def __init__(self, dim=256, identity_dynamics=False, encoder="vit", vit=None,
                 inv_weight=0.0, inv_pred_weight=0.5, inv_warmup=1000):  
        super().__init__()
        self.encoder = ViTEncoder(dim, **(vit or {})) if encoder == "vit" else CNNEncoder(dim)  # NEW
        self.predictor = Predictor(dim)
        self.identity_dynamics = identity_dynamics  # the score-0 floor: z never changes
        self.inv_weight, self.inv_pred_weight, self.inv_warmup = inv_weight, inv_pred_weight, inv_warmup  # NEW
        if inv_weight > 0:  # training-only head, deleted before export
            self.inv_head = MLP(2 * dim, [256, ACTION_DIM * SKIP], activation_layer=nn.GELU)

    def rollout(self, z, actions):
        out = [z]
        for k in range(actions.shape[1]):
            # (the floor keeps a zero-weight use of the actions so the export still has the `actions` input)
            z = z + 0 * actions[:, k, :1] if self.identity_dynamics else self.predictor(z, actions[:, k])
            out.append(z)
        return torch.stack(out, 1)

    def forward(self, frames, actions):
        return self.rollout(self.encoder(frames), actions)


class Windows(torch.utils.data.Dataset):
    """Every (episode, t) with HIST context frames before t and HORIZON steps after it.

    Returns frames uint8 [HIST + HORIZON, 64, 64, 3] at t - SPAN_BACK, ..., t + SPAN_FWD (SKIP apart) and the
    SPAN_FWD actions from t, grouped SKIP per step: [HORIZON, 2*SKIP].
    """

    def __init__(self, root, episodes=None):  # NEW: optional subset of episodes (for the train/validation split)
        self.c = corpus_loader.load(root)
        episodes = np.arange(len(self.c.lengths)) if episodes is None else episodes
        starts, ts = [], []
        for i in episodes:
            n = self.c.lengths[i]
            t = np.arange(SPAN_BACK, n - SPAN_FWD)
            starts.append(np.full(len(t), self.c.offsets[i]))
            ts.append(t)
        self.index = np.stack([np.concatenate(starts), np.concatenate(ts)], 1)
        # weight windows so every episode is drawn equally often, whatever its length
        self.weights = np.concatenate([np.full(len(t), 1.0 / len(t)) for t in ts])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s, t = self.index[i]
        rows = s + t + np.arange(-SPAN_BACK, SPAN_FWD + 1, SKIP)
        frames = torch.from_numpy(np.asarray(self.c.frames[rows]))
        actions = np.asarray(self.c.actions[s + t : s + t + SPAN_FWD]).reshape(HORIZON, ACTION_DIM * SKIP)
        return {"frames": frames, "actions": torch.from_numpy(actions.copy())}


def to_model_frames(u8):
    """uint8 [..., 64, 64, 3] -> float [..., 3, 64, 64] in [0, 1], as the evaluator feeds them."""
    return u8.float().div(255).movedim(-1, -3)


def info_nce(pred, target, temperature=0.1):
    logits = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T / temperature
    return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))


def jepa_forward(self, batch, stage):
    """Forward for prediction + VCReg + InfoNCE (+ inverse dynamics when enabled)."""
    frames = to_model_frames(batch["frames"])  # [B, HIST + HORIZON, 3, 64, 64]
    b = frames.shape[0]
    windows = torch.stack([frames[:, k : k + HIST] for k in range(HORIZON + 1)], 1)
    target = self.backbone.encoder(windows.flatten(0, 1)).view(b, HORIZON + 1, -1)
    pred = self.backbone.rollout(target[:, 0], batch["actions"])[:, 1:]
    pred_loss = F.mse_loss(pred, target[:, 1:])
    
    reg = self.vcreg(target.flatten(0, 1))
    reg_t = self.vcreg((target - target.mean(1, keepdim=True)).flatten(0, 1))
    
    nce = sum(info_nce(pred[:, k], target[:, k + 1]) for k in range(HORIZON)) / HORIZON
    loss = 25 * pred_loss + reg + reg_t + nce
    logs = {f"{stage}/pred": pred_loss, f"{stage}/vcreg": reg, f"{stage}/vcreg_t": reg_t, f"{stage}/nce": nce}

    if self.backbone.inv_weight > 0:
        head, acts = self.backbone.inv_head, batch["actions"].float()
        # 1. REAL part: head on real neighbouring embeddings (trains the head and the encoder)
        pairs = torch.cat([target[:, :-1], target[:, 1:]], -1)  # [B, HORIZON, 2D]
        inv = F.mse_loss(head(pairs.flatten(0, 1)).view(b, HORIZON, -1).float(), acts)
        loss = loss + self.backbone.inv_weight * inv
        logs[f"{stage}/inv"] = inv
        # 2. PREDICTOR part: one-step prediction from the real z_k (detached) must decode to the real action under a
        #    frozen copy of the head, so only the predictor receives gradient from it.
        if self.backbone.inv_pred_weight > 0:
            z_prev = target[:, :-1].detach()  # [B, HORIZON, D]
            one_step = self.backbone.predictor(z_prev.flatten(0, 1), batch["actions"].flatten(0, 1)).view(b, HORIZON, -1)
            frozen = {k: v.detach() for k, v in head.named_parameters()}  # head weights are not updated by this loss
            g = functional_call(head, frozen, (torch.cat([z_prev, one_step], -1).flatten(0, 1),)).view(b, HORIZON, -1)
            inv_p = F.mse_loss(g.float(), acts)
            ramp = min(1.0, getattr(self, "global_step", 0) / max(1, self.backbone.inv_warmup))
            loss = loss + self.backbone.inv_pred_weight * ramp * inv_p
            logs[f"{stage}/inv_pred"] = inv_p

    self.log_dict(logs, prog_bar=True)
    return {"loss": loss}


def fixed_subset(data, n, seed):  
    """The same random subset of windows every time, so numbers are comparable between evaluations."""
    idx = np.sort(np.random.default_rng(seed).choice(len(data), size=min(n, len(data)), replace=False))
    return torch.utils.data.Subset(data, idx.tolist())


@torch.no_grad()
def compute_metrics(model, data, dev, workers=2, batch_size=256) -> dict:  
    """Local metrics on a set of windows.

    skill_k : 1 - (error of the predicted z at t+5k) / (error of just copying z0). 1 = perfect, 0 = no better than
              "nothing changes", negative = worse. Scale-free, so models with different embedding sizes compare.
    action_sensitivity_k : how much the prediction moves when the actions are shuffled across the batch, relative to
              the copy-z0 error. Near 0 = the predictor ignores the actions.
    eff_rank : effective number of dimensions z0 uses (a collapse alarm; max is the embedding size).
    """
    was_training = model.training
    model.to(dev).eval()
    gen = torch.Generator(device=dev).manual_seed(0)
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=workers)
    sq_pred, sq_id, sq_shuf, n, z0s = torch.zeros(HORIZON), torch.zeros(HORIZON), torch.zeros(HORIZON), 0, []
    for batch in loader:
        frames = to_model_frames(batch["frames"].to(dev))
        acts = batch["actions"].to(dev).float()
        b = frames.shape[0]
        windows = torch.stack([frames[:, k : k + HIST] for k in range(HORIZON + 1)], 1)
        z = model.encoder(windows.flatten(0, 1)).view(b, HORIZON + 1, -1)
        zh = model.rollout(z[:, 0], acts)[:, 1:]
        zs = model.rollout(z[:, 0], acts[torch.randperm(b, device=dev, generator=gen)])[:, 1:]
        sq_pred += ((zh - z[:, 1:]) ** 2).sum(-1).sum(0).cpu()
        sq_id += ((z[:, :1] - z[:, 1:]) ** 2).sum(-1).sum(0).cpu()
        sq_shuf += ((zh - zs) ** 2).sum(-1).sum(0).cpu()
        n += b
        if sum(len(x) for x in z0s) < 4096:
            z0s.append(z[:, 0].float().cpu())
    z0 = torch.cat(z0s)
    sv = torch.linalg.svdvals(z0 - z0.mean(0))
    p = sv / sv.sum()
    model.train(was_training)
    return {"skill": (1 - sq_pred / sq_id).tolist(), "action_sensitivity": (sq_shuf / sq_id).tolist(),
            "eff_rank": torch.exp(-(p * torch.log(p + 1e-12)).sum()).item(), "n_windows": n}


def print_report(title, res) -> None:  
    row = lambda name, v: print(f"  {name:<24}" + " ".join(f"{x:8.3f}" for x in v), file=sys.stderr)
    print(f"\n[{title}]  windows: " + ", ".join(f"{k} {m['n_windows']}" for k, m in res.items()), file=sys.stderr)
    print(f"  {'steps ahead':<24}" + " ".join(f"{SKIP * (k + 1):8d}" for k in range(HORIZON)), file=sys.stderr)
    for name, m in res.items():
        row(f"skill, {name}", m["skill"])
    for name, m in res.items():
        row(f"action sens., {name}", m["action_sensitivity"])
    print("  eff. rank of z0: " + "   ".join(f"{k} {m['eff_rank']:.1f}" for k, m in res.items()), file=sys.stderr)


class PeriodicEval(pl.Callback): 
    """Every `every` steps: metrics on a fixed sample of train windows and of validation windows."""

    def __init__(self, every, sets, workers):
        self.every, self.sets, self.workers, self.history = every, sets, workers, []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == 0 or step % self.every:
            return
        res = {k: compute_metrics(pl_module.backbone, ds, pl_module.device, self.workers) for k, ds in self.sets.items()}
        self.history.append({"step": step, **res})
        print_report(f"step {step}", res)
        pl_module.train()


def export(model, out: Path) -> None:
    if hasattr(model, "inv_head"):  
        del model.inv_head
    model.eval().to("cpu")
    frames = torch.rand(BATCH, HIST, 3, SIZE, SIZE)
    actions = torch.randn(BATCH, HORIZON, ACTION_DIM * SKIP)
    torch.onnx.export(model, (frames, actions), str(out), input_names=["frames", "actions"], output_names=["z"],
                      opset_version=OPSET, dynamo=False)
    print(f"wrote {out}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path, default=Path("model.onnx"))
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4, help="learning rate")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--floor", action="store_true", help="export the untrained, no-dynamics floor model")
    parser.add_argument("--encoder", choices=["vit", "cnn"], default="vit", help="model")
    parser.add_argument("--vit-width", type=int, default=192)
    parser.add_argument("--vit-depth", type=int, default=4)
    parser.add_argument("--vit-heads", type=int, default=3)
    parser.add_argument("--patch", type=int, default=4)
    parser.add_argument("--val-frac", type=float, default=0.1, help="fraction of episodes held out for validation")
    parser.add_argument("--test-frac", type=float, default=0.1, help="fraction of episodes held out for the local test set")
    parser.add_argument("--final", action="store_true", help=" no holdout at all ")
    parser.add_argument("--eval-every", type=int, default=1000, help="steps between train/val reports (0 = never)")
    parser.add_argument("--eval-windows", type=int, default=4096, help=" windows per set in the periodic reports")
    parser.add_argument("--split-seed", type=int, default=0, help="seed of the episode split ")
    parser.add_argument("--inv-weight", type=float, default=1.0, help=" weight of the REAL inverse-dynamics loss (0 = off)")
    parser.add_argument("--inv-pred-weight", type=float, default=0.5, help=" weight of the frozen-head PREDICTOR loss (0 = off)")
    parser.add_argument("--inv-warmup", type=int, default=1000, help=" steps to ramp the predictor loss up")
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    if args.floor:
        export(WorldModel(identity_dynamics=True, encoder="cnn"), args.out)  
        return
    if args.corpus is None:
        parser.error("--corpus is required unless --floor")

    backbone = WorldModel(encoder=args.encoder,
                          vit=dict(width=args.vit_width, depth=args.vit_depth, heads=args.vit_heads, patch=args.patch),
                          inv_weight=args.inv_weight, inv_pred_weight=args.inv_pred_weight, inv_warmup=args.inv_warmup)
    n_params = sum(p.numel() for n, p in backbone.named_parameters() if not n.startswith("inv_head"))
    print(f"{args.encoder} encoder | exported model: {n_params / 1e6:.2f}M params = about {n_params * 4 / 2**20:.1f} MiB "
          f"as float32 (limit 20 MiB)", file=sys.stderr)
    module = spt.Module(
        backbone=backbone,
        vcreg=VCRegLoss(std_coeff=25, cov_coeff=1),
        forward=jepa_forward,
        optim={"optimizer": {"type": "AdamW", "lr": args.lr, "weight_decay": 1e-4},
               "scheduler": {"type": "CosineAnnealingLR", "T_max": args.steps}},
    )
    n_eps = len(corpus_loader.load(args.corpus))  # episode-level train / validation / test split
    if args.final:
        args.val_frac = args.test_frac = 0.0
    n_test = max(1, int(round(args.test_frac * n_eps))) if args.test_frac > 0 else 0
    n_val = max(1, int(round(args.val_frac * n_eps))) if args.val_frac > 0 else 0
    perm = np.random.default_rng(args.split_seed).permutation(n_eps)
    test_eps, val_eps = np.sort(perm[:n_test]), np.sort(perm[n_test : n_test + n_val])
    train_eps = np.sort(perm[n_test + n_val :])
    print(f"split: {len(train_eps)} train / {len(val_eps)} validation / {len(test_eps)} test episodes", file=sys.stderr)
    val_data = Windows(args.corpus, val_eps) if n_val else None
    test_data = Windows(args.corpus, test_eps) if n_test else None
    data = Windows(args.corpus, train_eps)
    sampler = torch.utils.data.WeightedRandomSampler(data.weights, num_samples=args.steps * args.batch_size)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, sampler=sampler,
                                         num_workers=args.workers, drop_last=True, persistent_workers=True)
    periodic = None
    if val_data is not None and args.eval_every > 0:  
        sets = {"train": fixed_subset(data, args.eval_windows, 0), "val": fixed_subset(val_data, args.eval_windows, 1)}
        periodic = PeriodicEval(args.eval_every, sets, min(args.workers, 2))
    trainer = pl.Trainer(
        callbacks=[periodic] if periodic else None,
        max_steps=args.steps,
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        logger=False,
        enable_checkpointing=False,
        log_every_n_steps=50,
    )
    spt.Manager(trainer=trainer, module=module, data=spt.data.DataModule(train=loader))()

    if val_data is not None or test_data is not None:  
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        w = min(args.workers, 4)
        final = {"train": compute_metrics(module.backbone, fixed_subset(data, args.eval_windows, 0), dev, w)}
        if val_data is not None:
            final["val"] = compute_metrics(module.backbone, val_data, dev, w)
        if test_data is not None:
            final["test"] = compute_metrics(module.backbone, test_data, dev, w)
        print_report("FINAL, after training", final)
        report = {"final": final, "history": periodic.history if periodic else [],
                  "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}
        args.out.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
        
    export(module.backbone, args.out)
    


if __name__ == "__main__":
    main()