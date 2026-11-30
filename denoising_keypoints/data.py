"""Episode-safe training windows using only the official recorded corpus."""
import importlib.util
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from world_model import HIST, SKIP, HORIZON

ROOT = Path(__file__).resolve().parent


def load_corpus(path):
    spec = importlib.util.spec_from_file_location('world_official_corpus', ROOT / 'official' / 'corpus_loader.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    corpus = module.load(str(path))
    if corpus.frames.dtype != np.uint8 or corpus.frames.shape[1:] != (64, 64, 3):
        raise ValueError('Expected uint8 corpus frames [N,64,64,3]')
    if corpus.actions.shape != (len(corpus.frames), 2) or corpus.actions.dtype != np.float32:
        raise ValueError('Expected float32 corpus actions [N,2]')
    if (corpus.offsets[0] != 0 or corpus.offsets[-1] != len(corpus.frames) or
            np.any(corpus.lengths <= 0)):
        raise ValueError('Invalid episode boundaries')
    return corpus


class Windows(Dataset):
    def __init__(self, corpus, episodes):
        self.corpus = corpus
        self.index, weights = [], []
        for e in episodes:
            n = int(corpus.lengths[e])
            times = range((HIST - 1) * SKIP, n - HORIZON * SKIP)
            if not len(times): continue
            self.index.extend((int(e), t) for t in times)
            weights.extend([1 / len(times)] * len(times))
        self.weights = torch.tensor(weights, dtype=torch.double)
        if not self.index: raise ValueError('No episodes long enough for three-frame history and 25-step future')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        episode, time = self.index[item]
        start = int(self.corpus.offsets[episode])
        rows = start + time + np.arange(-10, 26, SKIP)
        frames = np.asarray(self.corpus.frames[rows]).copy()
        actions = np.asarray(self.corpus.actions[start + time:start + time + 25]).copy().reshape(5, 10)
        return torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255, torch.from_numpy(actions)


def contexts(frames):
    """Eight images at 5-step spacing -> six overlapping 3-image contexts."""
    return torch.stack([frames[:, k:k + HIST] for k in range(HORIZON + 1)], dim=1)


def split_episodes(count, seed=42, validation_fraction=.1, test_fraction=.1):
    """Disjoint, reproducible whole-episode splits; no adjacent-frame leakage."""
    if count < 4 or not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError('Need >=4 episodes and positive validation/test fractions below 1')
    if validation_fraction + test_fraction >= 1:
        raise ValueError('Validation and test fractions must sum to less than 1')
    n_val, n_test = max(1, int(count * validation_fraction)), max(1, int(count * test_fraction))
    if n_val + n_test >= count: raise ValueError('Split leaves no training episodes')
    order = np.random.default_rng(seed).permutation(count)
    return order[n_val+n_test:], order[:n_val], order[n_val:n_val+n_test]


def sample_windows(dataset, limit, seed):
    """Deterministic unique windows, round-robin across shuffled episodes."""
    if limit == 0 or limit >= len(dataset): return list(range(len(dataset)))
    if limit < 0: raise ValueError('Window limit must be nonnegative')
    groups = {}
    for i, (episode, _) in enumerate(dataset.index): groups.setdefault(episode, []).append(i)
    rng = np.random.default_rng(seed)
    pools = [rng.permutation(values).tolist() for values in groups.values()]
    rng.shuffle(pools)
    result = []
    while len(result) < limit:
        for pool in pools:
            if pool: result.append(pool.pop())
            if len(result) == limit: break
    return result
