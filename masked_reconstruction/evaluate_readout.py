"""Compare real and forecast embeddings against the same image-derived positions."""

import argparse
import csv
from pathlib import Path
import zipfile

import numpy as np
import onnxruntime as ort

from train_masked_autoencoder import episode_split, extract_member, prepare_data
from train_dynamics import ACTION_DIM, EXPORT_BATCH, HORIZON, SKIP

HISTORY = np.array([-2 * SKIP, -SKIP, 0])
HORIZONS = np.arange(1, HORIZON + 1) * SKIP


def positions(frames):
    """Return (x, y) pixel centers of the red or green marker, or NaNs."""
    rgb = frames.astype(np.int16)
    red, green, blue = np.moveaxis(rgb, -1, 0)
    red_weight = np.maximum(red - np.maximum(green, blue) - 100, 0)
    green_weight = np.maximum(green - np.maximum(red, blue) - 45, 0)
    red_total = red_weight.sum(axis=(1, 2))
    green_total = green_weight.sum(axis=(1, 2))
    weight = red_weight + green_weight
    total = red_total + green_total
    valid = ((red_total > 0) ^ (green_total > 0)) & (
        (weight > 0).sum(axis=(1, 2)) >= 2
    )
    coordinates = np.arange(frames.shape[1])
    labels = np.full((len(frames), 2), np.nan)
    labels[valid, 0] = (weight[valid].sum(axis=1) @ coordinates) / total[valid]
    labels[valid, 1] = (weight[valid].sum(axis=2) @ coordinates) / total[valid]
    return labels


def batches(indices):
    for start in range(0, len(indices), EXPORT_BATCH):
        yield indices[start:start + EXPORT_BATCH]


def encode(session, frames, times, actions=None):
    """Evaluate one fixed-size ONNX batch and discard padded examples."""
    count = len(times)
    times = np.pad(times, (0, EXPORT_BATCH - count), mode="edge")
    images = frames[times[:, None] + HISTORY].transpose(0, 1, 4, 2, 3)
    images = images.astype(np.float32) / 255
    if actions is None:
        blocks = np.zeros((EXPORT_BATCH, HORIZON, SKIP * ACTION_DIM), np.float32)
    else:
        rows = times[:, None] + np.arange(SKIP * HORIZON)
        blocks = actions[rows].reshape(EXPORT_BATCH, HORIZON, SKIP * ACTION_DIM)
    result, = session.run(None, {"frames": images, "actions": blocks})
    return result[:count]


def fit_probe(embeddings, labels, ridge):
    mean = embeddings.mean(axis=0)
    scale = embeddings.std(axis=0)
    scale[scale < 1e-8] = 1
    features = (embeddings - mean) / scale
    center = labels.mean(axis=0)
    gram = features.T @ features
    penalty = ridge * len(labels) * np.eye(features.shape[1])
    weights = np.linalg.solve(gram + penalty, features.T @ (labels - center))

    def probe(z):
        return ((z - mean) / scale) @ weights + center

    return probe


def evaluate(session, frames, actions, offsets, splits, ridge, eval_split, smoke_test):
    train_times = np.concatenate([
        np.arange(offsets[e] + 2 * SKIP, offsets[e + 1]) for e in splits["train"]
    ])
    eval_times = np.concatenate([
        np.arange(offsets[e] + 2 * SKIP, offsets[e + 1] - HORIZONS[-1])
        for e in splits[eval_split]
    ])
    if smoke_test:
        train_times = train_times[:4 * EXPORT_BATCH]
        eval_times = eval_times[:2 * EXPORT_BATCH]
    if len(train_times) < 2 or not len(eval_times):
        raise ValueError("Need at least two training windows and one evaluation rollout.")

    train_pairs = []
    for times in batches(train_times):
        labels = positions(frames[times])
        valid = np.isfinite(labels[:, 0])
        if valid.any():
            train_pairs.append((encode(session, frames, times[valid])[:, 0], labels[valid]))
    if not train_pairs or sum(len(x) for x, _ in train_pairs) < 2:
        raise ValueError("Too few detectable marker positions to fit the readout.")
    features, labels = map(np.concatenate, zip(*train_pairs))
    probe = fit_probe(features.astype(np.float64), labels, ridge)
    print(f"Probe fit on {len(labels):,}/{len(train_times):,} training windows.", flush=True)

    # Rows are horizons, columns are real embedding, forecast, and last real position.
    errors = np.zeros((HORIZON, 3))
    counts = np.zeros(HORIZON, dtype=int)
    for times in batches(eval_times):
        forecast = encode(session, frames, times, actions)
        start_position = positions(frames[times])
        for index, horizon in enumerate(HORIZONS):
            future = times + horizon
            target = positions(frames[future])
            valid = np.isfinite(target[:, 0]) & np.isfinite(start_position[:, 0])
            if valid.any():
                real = encode(session, frames, future[valid])[:, 0]
                estimates = np.stack([
                    probe(real), probe(forecast[valid, index + 1]), start_position[valid],
                ], axis=1)
                errors[index] += np.linalg.norm(estimates - target[valid, None], axis=-1).sum(axis=0)
                counts[index] += valid.sum()
    if not counts.all():
        raise ValueError("At least one forecast horizon has no detectable marker targets.")
    return errors / counts[:, None], counts, len(eval_times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("challenge_cache"))
    parser.add_argument("--split", type=Path)
    parser.add_argument("--eval-split", choices=("val", "test"), default="val")
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--ridge must be finite and positive.")
    split_path = args.split or args.data_dir / "episode_split_80_10_10.json"
    if not split_path.is_file():
        parser.error(f"Use the episode split from model training: {split_path}")

    frame_path, offsets = prepare_data(args.dataset, args.data_dir)
    source = args.data_dir / "train.npz" if args.dataset.suffix == ".zip" else args.dataset
    action_path = args.data_dir / "actions.npy"
    with zipfile.ZipFile(source) as archive:
        extract_member(archive, "actions.npy", action_path)
    frames = np.load(frame_path, mmap_mode="r")
    actions = np.load(action_path, mmap_mode="r")
    splits = episode_split(split_path, len(offsets) - 1, seed=0)
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    errors, counts, total = evaluate(
        session, frames, actions, offsets, splits, args.ridge, args.eval_split, args.smoke_test
    )
    header = ("horizon", "representation_px", "forecast_px", "persistence_px", "scored", "available")
    rows = [(int(h), *row, int(count), total) for h, row, count in zip(HORIZONS, errors, counts)]
    print(",".join(header))
    for horizon, real, forecast, persistence, count, total in rows:
        print(f"{horizon},{real:.4f},{forecast:.4f},{persistence:.4f},{count},{total}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
