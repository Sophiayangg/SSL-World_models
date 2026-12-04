"""Pretrain on train.zip or train.npz with NumPy and PyTorch.

Example:
    python train_masked_autoencoder.py train.zip --data-dir challenge_cache
Pass --smoke-test to check one training batch and one validation batch.
Reuse the generated episode split JSON across the four SSL methods.
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

IMAGE_SIZE = 64
DEFAULT_PATCH_SIZE = 8
HISTORY = (0, 5, 10)


def extract_member(archive, name, destination):
    if destination.exists():
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        temporary_path = Path(output.name)
        try:
            with archive.open(name) as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            output.close()
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)


def prepare_data(source, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            extract_member(archive, "train.npz", directory / "train.npz")
        source = directory / "train.npz"
    with zipfile.ZipFile(source) as archive:
        for name in ("frames.npy", "offsets.npy"):
            extract_member(archive, name, directory / name)
    return directory / "frames.npy", np.load(directory / "offsets.npy")


def episode_split(path, count, seed):
    if path.exists():
        splits = json.loads(path.read_text())
    else:
        episodes = np.random.default_rng(seed).permutation(count)
        train_end = 80 * count // 100
        val_end = 90 * count // 100
        splits = {
            "train": episodes[:train_end].tolist(),
            "val": episodes[train_end:val_end].tolist(),
            "test": episodes[val_end:].tolist(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(splits, indent=2) + "\n")
    assigned = [episode for split in ("train", "val", "test") for episode in splits[split]]
    if sorted(assigned) != list(range(count)) or not all(splits.values()):
        raise ValueError("Train, validation and test must partition the episode IDs.")
    return splits


class ObservationWindows(Dataset):
    def __init__(self, frame_path, offsets, episodes):
        self.frames = np.load(frame_path, mmap_mode="r")
        self.starts = np.concatenate([
            np.arange(offsets[episode], offsets[episode + 1] - HISTORY[-1])
            for episode in episodes
        ])

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        indices = self.starts[index] + np.asarray(HISTORY)
        frames = torch.from_numpy(self.frames[indices]).permute(0, 3, 1, 2)
        return frames.float().div_(255)


class MaskedAutoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        encoder = []
        input_channels = 12
        for channels in (32, 48, 64, 96):
            encoder.extend([
                nn.Conv2d(input_channels, channels, 4, stride=2, padding=1),
                nn.GELU(),
            ])
            input_channels = channels
        self.encoder = nn.Sequential(*encoder, nn.Flatten(), nn.Linear(1536, latent_dim))
        decoder = [nn.Linear(latent_dim, 1536), nn.Unflatten(1, (96, 4, 4))]
        input_channels = 96
        for channels in (64, 48, 32, 9):
            decoder.append(nn.ConvTranspose2d(input_channels, channels, 4, stride=2, padding=1))
            if channels != 9:
                decoder.append(nn.GELU())
            input_channels = channels
        self.decoder = nn.Sequential(*decoder, nn.Sigmoid())

    def encode(self, frames, mask=None):
        # One extra channel per frame tells the encoder which patches were hidden.
        if mask is None:
            mask = torch.zeros_like(frames[:, :, :1], dtype=torch.bool)
        encoder_input = torch.cat((frames.masked_fill(mask, 0), mask.to(frames.dtype)), dim=2)
        return self.encoder(encoder_input.flatten(1, 2))

    def forward(self, frames, mask):
        latent = self.encode(frames, mask)
        return self.decoder(latent).reshape_as(frames)


def patch_mask(batch_size, ratio, generator, device, motion=None, *, patch_size=DEFAULT_PATCH_SIZE):
    side = IMAGE_SIZE // patch_size
    count = side * side
    hidden = round(ratio * count)
    # Generate independent masks across frames, with exactly hidden patches each.
    priorities = torch.rand(batch_size, 3, count, generator=generator)
    if motion is not None:
        # Protect one patch per window, choosing among those with the most changed pixels.
        patch_counts = motion.reshape(batch_size, 3, side, patch_size, side, patch_size)
        patch_counts = patch_counts.sum(dim=(3, 5)).reshape_as(priorities).cpu()
        most_changed = patch_counts.amax(dim=(1, 2), keepdim=True)
        candidates = (patch_counts == most_changed) & (most_changed > 0)
        best = priorities.masked_fill(~candidates, -1).flatten(1).argmax(dim=1)
        protected = torch.arange(3 * count)[None, :] == best[:, None]
        protected = protected.reshape_as(candidates) & candidates
        priorities = priorities.masked_fill(protected, float("inf"))
    order = priorities.argsort(dim=-1)
    patches = torch.zeros_like(order, dtype=torch.bool)
    patches.scatter_(-1, order[..., :hidden], True)
    return (
        patches.reshape(batch_size, 3, 1, side, side)
        .repeat_interleave(patch_size, dim=-2)
        .repeat_interleave(patch_size, dim=-1)
        .to(device)
    )


def motion_regions(frames, threshold):
    # Associate each frame with changes to its nearest temporal neighbors.
    changed = (frames[:, 1:] - frames[:, :-1]).abs().amax(dim=2, keepdim=True) > threshold
    earlier, later = changed.unbind(dim=1)
    return torch.stack((earlier, earlier | later, later), dim=1)


def masked_reconstruction_loss(prediction, frames, mask, motion_weight, motion_threshold):
    squared_error = (prediction - frames).square()
    if motion_weight == 1:
        if mask is None:
            return squared_error.mean()
        return (squared_error * mask).sum() / (3 * mask.sum())
    foreground = motion_regions(frames, motion_threshold)
    weights = 1 + (motion_weight - 1) * foreground
    if mask is not None:
        weights = weights * mask
    return (squared_error * weights).sum() / (3 * weights.sum())


def balanced_reconstruction_terms(prediction, frames, mask, motion_threshold):
    """Return squared-error sums and RGB-value counts for motion and static pixels."""
    motion = motion_regions(frames, motion_threshold)
    static = ~motion
    if mask is not None:
        motion = motion & mask
        static = static & mask
    error = (prediction - frames).float().square().sum(dim=2, keepdim=True)
    sums = torch.stack(((error * motion).sum(), (error * static).sum()))
    counts = frames.shape[2] * torch.stack((motion.sum(), static.sum()))
    return sums, counts


def balanced_mean(sums, counts):
    means = sums / counts.clamp_min(1)
    return means.sum() / (counts > 0).sum().clamp_min(1)


def run_epoch(
    model, loader, device, ratio, generator, optimizer=None, limit=None,
    *, motion_weight=1.0, motion_threshold=0.08, balanced_motion_loss=False,
    motion_aware_mask=False, patch_size=DEFAULT_PATCH_SIZE,
):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    if balanced_motion_loss:
        group_sums = torch.zeros(2, device=device)
        group_counts = torch.zeros(2, dtype=torch.long, device=device)
    with torch.set_grad_enabled(training):
        for batch_index, frames in enumerate(loader):
            frames = frames.to(device)
            motion = None
            if training and motion_aware_mask:
                motion = motion_regions(frames, motion_threshold)
            mask = (
                patch_mask(len(frames), ratio, generator, device, motion, patch_size=patch_size)
                if ratio else None
            )
            prediction = model(frames, mask)
            if balanced_motion_loss:
                sums, counts = balanced_reconstruction_terms(prediction, frames, mask, motion_threshold)
                loss = balanced_mean(sums, counts)
                group_sums += sums.detach()
                group_counts += counts
            else:
                loss = masked_reconstruction_loss(prediction, frames, mask, motion_weight, motion_threshold)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if not balanced_motion_loss:
                total_loss += loss.item() * len(frames)
                total_examples += len(frames)
            if limit is not None and batch_index + 1 == limit:
                break
    if not balanced_motion_loss:
        return total_loss / total_examples, None
    sums, counts = group_sums.cpu(), group_counts.cpu()
    means = [float(sums[i] / count) if count else None for i, count in enumerate(counts)]
    return balanced_mean(sums, counts).item(), means


def format_group_errors(metrics):
    if metrics is None:
        return ""
    moving, static = ("n/a" if value is None else f"{value:.6f}" for value in metrics)
    return f" (moving {moving}, static {static})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("challenge_cache"))
    parser.add_argument("--split", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--mask-ratio", type=float, default=0.5,
                        help="Use 0 to reconstruct all pixels from clean frames.")
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE,
                        choices=(1, 2, 4, 8, 16, 32),
                        help="Side length in pixels of each training mask patch.")
    parser.add_argument("--val-patch-size", type=int, default=None,
                        choices=(1, 2, 4, 8, 16, 32),
                        help="Validation patch size. Defaults to the training patch size.")
    parser.add_argument("--motion-weight", type=float, default=1.0,
                        help="Weight for moving pixels included in the reconstruction loss.")
    parser.add_argument("--balanced-motion-loss", action="store_true",
                        help="Average moving and static reconstruction errors with equal weight.")
    parser.add_argument("--motion-aware-mask", action="store_true",
                        help="Keep one motion-rich patch visible during training; validation uses random masks.")
    parser.add_argument("--motion-threshold", type=float, default=0.08,
                        help="Minimum RGB channel change on the [0, 1] scale.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.mask_ratio < 1:
        parser.error("--mask-ratio must be at least 0 and below 1.")
    args.val_patch_size = args.val_patch_size or args.patch_size
    if args.mask_ratio:
        for size in (args.patch_size, args.val_patch_size):
            count = (IMAGE_SIZE // size) ** 2
            if not 0 < round(args.mask_ratio * count) < count:
                parser.error(f"The mask ratio must leave both hidden and visible patches at size {size}.")
    if args.epochs < 1 or args.batch_size < 1 or not 1 <= args.latent_dim <= 1024:
        parser.error("Use positive epochs and batch size, and a latent dimension from 1 to 1024.")

    if not math.isfinite(args.motion_weight) or args.motion_weight < 1:
        parser.error("--motion-weight must be finite and at least 1.")
    if args.motion_aware_mask and args.mask_ratio == 0:
        parser.error("--motion-aware-mask requires a positive mask ratio.")
    if args.balanced_motion_loss and args.motion_weight != 1:
        parser.error("Use --balanced-motion-loss without --motion-weight.")
    if not 0 <= args.motion_threshold <= 1:
        parser.error("--motion-threshold must be between 0 and 1.")
    if args.output is None:
        if args.mask_ratio == 0:
            name = "motion_weighted_unmasked" if args.motion_weight > 1 else "unmasked"
        else:
            name = "motion_weighted" if args.motion_weight > 1 else "masked"
        if args.balanced_motion_loss:
            name = f"balanced_{name}"
        if args.motion_aware_mask:
            name = f"motion_aware_{name}"
        if args.mask_ratio and args.patch_size != DEFAULT_PATCH_SIZE:
            name = f"{name}_patch{args.patch_size}"
        args.output = Path(f"{name}_autoencoder.pt")

    torch.manual_seed(args.seed)
    device = args.device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    frame_path, offsets = prepare_data(args.dataset, args.data_dir)
    split_path = args.split or args.data_dir / "episode_split_80_10_10.json"
    splits = episode_split(split_path, len(offsets) - 1, args.seed)
    train = ObservationWindows(frame_path, offsets, splits["train"])
    val = ObservationWindows(frame_path, offsets, splits["val"])
    print(f"Device: {device}. Windows: {len(train):,} train, {len(val):,} validation.", flush=True)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=args.batch_size)

    model = MaskedAutoencoder(args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train_masks = torch.Generator().manual_seed(args.seed + 1)
    loss_options = {
        "motion_weight": args.motion_weight,
        "motion_threshold": args.motion_threshold,
        "balanced_motion_loss": args.balanced_motion_loss,
        "motion_aware_mask": args.motion_aware_mask,
    }
    loss_name = "masked MSE" if args.mask_ratio else "full-frame MSE"
    if args.balanced_motion_loss:
        loss_name = f"balanced {loss_name}"
    elif args.motion_weight > 1:
        loss_name = f"motion-weighted {loss_name}"
    best_val = float("inf")
    for epoch in range(1, (1 if args.smoke_test else args.epochs) + 1):
        limit = 1 if args.smoke_test else None
        train_loss, train_groups = run_epoch(model, train_loader, device, args.mask_ratio, train_masks, optimizer, limit, patch_size=args.patch_size, **loss_options)
        # Use the same validation masks every epoch for checkpoint selection.
        val_masks = torch.Generator().manual_seed(args.seed + 2)
        val_loss, val_groups = run_epoch(model, val_loader, device, args.mask_ratio, val_masks, limit=limit, patch_size=args.val_patch_size, **loss_options)
        print(
            f"Epoch {epoch}: train {loss_name} {train_loss:.6f}{format_group_errors(train_groups)}, "
            f"val {loss_name} {val_loss:.6f}{format_group_errors(val_groups)}",
            flush=True,
        )
        if not args.smoke_test and val_loss < best_val:
            best_val = val_loss
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "latent_dim": args.latent_dim,
                "mask_ratio": args.mask_ratio,
                "patch_size": args.patch_size,
                "val_patch_size": args.val_patch_size,
                **loss_options,
                "epoch": epoch,
                "val_reconstruction_mse": val_loss,
                **({"val_masked_mse": val_loss} if args.mask_ratio else {}),
            }, args.output)


if __name__ == "__main__":
    main()
