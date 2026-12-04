"""Training windows over the challenge corpus, memory-mapped (nothing is loaded up front).

Each item is one clip: the HIST + HORIZON = 8 observations o[t-10], o[t-5], ..., o[t+25] (SKIP = 5 steps apart)
and the 25 actions a[t], ..., a[t+24] grouped SKIP per step, exactly as the challenge contract lays them out.
The 6 encoder windows (current + 5 future) are cut from the clip on the GPU by `make_windows`.
"""

import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "train.npz"
DEFAULT_SPLITS = HERE / "splits.npz"

HIST, HORIZON, SKIP, ACTION_DIM, SIZE = 3, 5, 5, 2, 64
SPAN_BACK = (HIST - 1) * SKIP  # 10 steps of history before t
SPAN_FWD = HORIZON * SKIP      # 25 steps after t


def mmap_npz(path):
    """Memory-map every array of an uncompressed .npz (same approach as the challenge's corpus_loader.py)."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{info.filename} in {path} is compressed; it cannot be memory-mapped")
            with open(path, "rb") as f:
                f.seek(info.header_offset)
                header = f.read(30)
                name_len = int.from_bytes(header[26:28], "little")
                extra_len = int.from_bytes(header[28:30], "little")
                f.seek(info.header_offset + 30 + name_len + extra_len)
                version = np.lib.format.read_magic(f)
                read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                        else np.lib.format.read_array_header_2_0)
                shape, fortran, dtype = read(f)
                offset = f.tell()
            out[info.filename[:-4]] = np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset,
                                                order="F" if fortran else "C")
    return out


class Corpus:
    def __init__(self, path=DEFAULT_DATA):
        arrays = mmap_npz(str(path))
        self.frames, self.actions = arrays["frames"], arrays["actions"]
        self.offsets = np.asarray(arrays["offsets"])


def load_split(split, splits_path=DEFAULT_SPLITS):
    with np.load(splits_path) as s:
        return np.asarray(s[split])


class WorldModelDataset(Dataset):
    """All (episode, t) windows of a split. Returns (clip uint8 [8, 64, 64, 3], actions float32 [5, 10])."""

    def __init__(self, split="train", data_path=DEFAULT_DATA, splits_path=DEFAULT_SPLITS):
        self.data_path = str(data_path)
        offsets = Corpus(data_path).offsets
        ts, weights = [], []
        for e in load_split(split, splits_path):
            t = np.arange(offsets[e] + SPAN_BACK, offsets[e + 1] - SPAN_FWD)  # absolute row of o[t]
            ts.append(t)
            # Weight windows so every episode is drawn equally often: the maze episodes are 100 steps and the
            # two-room ones 50, so uniform-over-windows sampling would give 82% maze.
            weights.append(np.full(len(t), 1.0 / len(t)))
        self.t = np.concatenate(ts)
        self.weights = np.concatenate(weights)
        self._corpus = None  # opened lazily, once per DataLoader worker

    def __len__(self):
        return len(self.t)

    @property
    def corpus(self):
        if self._corpus is None:
            self._corpus = Corpus(self.data_path)
        return self._corpus

    def __getitem__(self, i):
        t = int(self.t[i])
        rows = t + np.arange(-SPAN_BACK, SPAN_FWD + 1, SKIP)  # t-10, t-5, ..., t+25
        clip = np.asarray(self.corpus.frames[rows])
        actions = np.asarray(self.corpus.actions[t:t + SPAN_FWD]).reshape(HORIZON, ACTION_DIM * SKIP)
        return torch.from_numpy(clip), torch.from_numpy(actions.copy())

    def balanced_subset(self, n, seed=0):
        """A fixed, episode-balanced random subset of indices (in random order, so batches mix episodes)."""
        rng = np.random.default_rng(seed)
        p = self.weights / self.weights.sum()
        return rng.choice(len(self), size=min(n, len(self)), replace=False, p=p)


def to_float(clip_u8):
    """uint8 [..., 64, 64, 3] -> float32 [..., 3, 64, 64] in [0, 1], as the evaluator feeds frames."""
    return clip_u8.float().div(255).movedim(-1, -3)


def make_windows(clip):
    """[B, HIST + HORIZON, 3, 64, 64] -> [B, HORIZON + 1, HIST, 3, 64, 64]; window k ends at o[t + 5k]."""
    return torch.stack([clip[:, k:k + HIST] for k in range(HORIZON + 1)], 1)


if __name__ == "__main__":
    ds = WorldModelDataset("train")
    clip, actions = ds[0]
    print("windows:", len(ds), "| clip:", tuple(clip.shape), clip.dtype, "| actions:", tuple(actions.shape))
