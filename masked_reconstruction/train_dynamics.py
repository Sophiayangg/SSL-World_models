"""Train a causal five-step dynamics model on a frozen masked autoencoder."""

import argparse
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_masked_autoencoder import (
    HISTORY, MaskedAutoencoder, ObservationWindows, episode_split,
    extract_member, prepare_data,
)

SKIP = 5
HORIZON = 5
ACTION_DIM = 2
EXPORT_BATCH = 64


class WorldModel(nn.Module):
    def __init__(self, autoencoder, latent_dim, hidden=512):
        super().__init__()
        self.autoencoder = autoencoder.requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + SKIP * ACTION_DIM, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent_dim),
        )

    def rollout(self, z, actions):
        trajectory = [z]
        for step in range(HORIZON):
            z = z + self.predictor(torch.cat((z, actions[:, step]), dim=-1))
            trajectory.append(z)
        return torch.stack(trajectory, dim=1)

    def forward(self, frames, actions):
        return self.rollout(self.autoencoder.encode(frames), actions)


class RolloutWindows(Dataset):
    def __init__(self, observations, actions, offsets, latents=None):
        self.frames = observations.frames
        self.actions = actions
        self.latents = latents
        starts = observations.starts
        boundaries = offsets[np.searchsorted(offsets, starts, side="right")]
        self.starts = starts[starts + HISTORY[-1] + SKIP * HORIZON < boundaries]

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        current = start + HISTORY[-1]
        actions = self.actions[current:current + SKIP * HORIZON].copy()
        actions = torch.from_numpy(actions.reshape(HORIZON, SKIP * ACTION_DIM))
        if self.latents is not None:
            rows = start + np.arange(HORIZON + 1) * SKIP
            return self.latents[rows], actions

        rows = start + np.arange(len(HISTORY) + HORIZON) * SKIP
        frames = torch.from_numpy(self.frames[rows]).permute(0, 3, 1, 2)
        return frames.float().div_(255), actions


@torch.no_grad()
def precompute_latents(model, observations, batch_size, device, latent_dim):
    # Key the latent table by the first frame index of each observation window.
    table = torch.empty(len(observations.frames), latent_dim)
    loader = DataLoader(observations, batch_size=batch_size)
    for batch_index, frames in enumerate(loader):
        start = batch_index * batch_size
        rows = observations.starts[start:start + len(frames)]
        table[rows] = model.autoencoder.encode(frames.to(device)).cpu()
    return table


def run_epoch(model, loader, device, optimizer=None, smoke_test=False):
    training = optimizer is not None
    model.predictor.train(training)
    errors = torch.zeros(HORIZON, device=device)
    baseline = torch.zeros_like(errors)
    count = 0
    with torch.set_grad_enabled(training):
        for observations, actions in loader:
            observations, actions = observations.to(device), actions.to(device)
            if smoke_test:
                windows = torch.stack([
                    observations[:, step:step + len(HISTORY)]
                    for step in range(HORIZON + 1)
                ], dim=1)
                with torch.no_grad():
                    observations = model.autoencoder.encode(windows.flatten(0, 1))
                    observations = observations.reshape(len(actions), HORIZON + 1, -1)

            current, target = observations[:, 0], observations[:, 1:]
            prediction = model.rollout(current, actions)[:, 1:]
            squared = (prediction - target).square()
            if training:
                optimizer.zero_grad(set_to_none=True)
                squared.mean().backward()
                optimizer.step()
            errors += squared.detach().mean(dim=-1).sum(dim=0)
            baseline += (current[:, None] - target).square().mean(dim=-1).sum(dim=0)
            count += len(actions)
            if smoke_test:
                break
    if not count:
        raise ValueError("This split has no valid rollout windows.")
    return (errors / count).tolist(), (baseline / count).tolist()


def export(model, path):
    model.cpu().eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = torch.zeros(EXPORT_BATCH, 3, 3, 64, 64)
    actions = torch.zeros(EXPORT_BATCH, HORIZON, SKIP * ACTION_DIM)
    torch.onnx.export(
        model, (frames, actions), str(path), input_names=["frames", "actions"],
        output_names=["z"], opset_version=17, dynamo=False, external_data=False,
    )
    size = path.stat().st_size
    if size > 20 * 1024 * 1024:
        raise ValueError(f"ONNX file exceeds 20 MiB ({size:,} bytes).")
    print(f"Exported {path} ({size / 1024**2:.2f} MiB).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--encoder", type=Path, default=Path("masked_autoencoder.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("challenge_cache"))
    parser.add_argument("--split", type=Path)
    parser.add_argument("--out", type=Path, default=Path("model.onnx"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--test", action="store_true", help="Score the selected model on the local test split.")
    parser.add_argument("--smoke-test", action="store_true", help="Run one batch per split and export a debug model.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")
    split_path = args.split or args.data_dir / "episode_split_80_10_10.json"
    if not split_path.is_file():
        parser.error(f"Reuse the episode split from autoencoder training: {split_path}")
    if args.smoke_test and args.out == Path("model.onnx"):
        args.out = Path("smoke_model.onnx")

    torch.manual_seed(args.seed)
    device = args.device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    frame_path, offsets = prepare_data(args.dataset, args.data_dir)
    npz_path = args.data_dir / "train.npz" if args.dataset.suffix == ".zip" else args.dataset
    action_path = args.data_dir / "actions.npy"
    with zipfile.ZipFile(npz_path) as archive:
        extract_member(archive, "actions.npy", action_path)
    actions = np.load(action_path, mmap_mode="r")
    splits = episode_split(split_path, len(offsets) - 1, args.seed)

    checkpoint = torch.load(args.encoder, map_location="cpu", weights_only=True)
    latent_dim = checkpoint["latent_dim"]
    autoencoder = MaskedAutoencoder(latent_dim)
    autoencoder.load_state_dict(checkpoint["model_state_dict"])
    model = WorldModel(autoencoder, latent_dim).to(device).eval()
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=args.lr)

    def loader_for(split):
        observations = ObservationWindows(frame_path, offsets, splits[split])
        latents = None
        if not args.smoke_test:
            print(f"Encoding {len(observations):,} {split} windows on {device}.", flush=True)
            latents = precompute_latents(model, observations, args.batch_size, device, latent_dim)
        windows = RolloutWindows(observations, actions, offsets, latents)
        return DataLoader(windows, batch_size=args.batch_size, shuffle=split == "train")

    train = loader_for("train")
    val = loader_for("val")
    best_score = float("inf")
    for epoch in range(1, (1 if args.smoke_test else args.epochs) + 1):
        train_errors, _ = run_epoch(model, train, device, optimizer, args.smoke_test)
        val_errors, persistence = run_epoch(model, val, device, smoke_test=args.smoke_test)
        score = sum(val_errors) / HORIZON
        print(f"Epoch {epoch}: train MSE {sum(train_errors) / HORIZON:.6g}, val MSE {score:.6g}", flush=True)
        if score < best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.predictor.state_dict().items()}
            best_errors, best_baseline = val_errors, persistence

    model.predictor.load_state_dict(best_state)
    print("Horizons: +5, +10, +15, +20, +25")
    print("Validation MSE:", best_errors)
    print("Validation persistence MSE:", best_baseline)
    if args.test:
        errors, baseline = run_epoch(model, loader_for("test"), device, smoke_test=args.smoke_test)
        print("Local test MSE:", errors)
        print("Local test persistence MSE:", baseline)
    export(model, args.out)


if __name__ == "__main__":
    main()
