"""Score an exported world model on held-out episodes without retraining."""

import argparse
from pathlib import Path
import zipfile

import numpy as np
import onnxruntime as ort

from evaluate_readout import HISTORY, HORIZONS, batches, encode
from train_masked_autoencoder import episode_split, extract_member, prepare_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("challenge_cache"))
    parser.add_argument("--eval-split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    if not args.split.is_file():
        parser.error(f"Expected the original training split file: {args.split}")

    frame_path, offsets = prepare_data(args.dataset, args.data_dir)
    source = args.data_dir / "train.npz" if args.dataset.suffix == ".zip" else args.dataset
    action_path = args.data_dir / "actions.npy"
    with zipfile.ZipFile(source) as archive:
        extract_member(archive, "actions.npy", action_path)
    frames = np.load(frame_path, mmap_mode="r")
    actions = np.load(action_path, mmap_mode="r")
    splits = episode_split(args.split, len(offsets) - 1, seed=0)
    times = np.array([
        t for episode in splits[args.eval_split]
        for t in range(offsets[episode] - HISTORY[0], offsets[episode + 1] - HORIZONS[-1])
    ], dtype=np.int64)
    if not len(times):
        parser.error("No valid rollout windows in the requested split.")

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    totals = np.zeros(len(HORIZONS))
    for batch in batches(times):
        forecast = encode(session, frames, batch, actions)
        for index, horizon in enumerate(HORIZONS):
            target = encode(session, frames, batch + horizon)[:, 0]
            error = forecast[:, index + 1].astype(np.float64) - target
            totals[index] += np.square(error).mean(axis=1).sum()

    mse = totals / len(times)
    print(f"{args.eval_split} rollout windows: {len(times):,}")
    print("MSE by horizon:", dict(zip(HORIZONS.tolist(), mse.tolist())))
    print(f"{args.eval_split} latent MSE: {mse.mean():.8g}")


if __name__ == "__main__":
    main()
