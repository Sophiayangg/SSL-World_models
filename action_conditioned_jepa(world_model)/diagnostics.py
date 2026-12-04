"""Representation-collapse and dynamics diagnostics for any model that follows the challenge contract.

It only calls model(frames [64, 3, 3, 64, 64], actions [64, 5, 10]) -> z [64, 6, D], so it works the same on a
training checkpoint, the exported ONNX file, or the old (backed-up) model:

    python diagnostics.py --model runs/<job>/best.pth
    python diagnostics.py --model runs/<job>/model.onnx
    python diagnostics.py --model backups/2026-11-18_v1_vit_ema_collapsed/checkpoints/best_world_model.pth \
                          --code-dir backups/2026-11-18_v1_vit_ema_collapsed/code

For each sampled clip it embeds the 6 real observations o[t], o[t+5], ..., o[t+25] (z[:, 0] of each window),
rolls the predictor out from o[t] with the true actions and with another clip's actions, and measures:

    effective_rank       participation ratio of the embedding covariance spectrum  (collapsed v1 model: 1.0)
    top_eig_share        share of variance on the largest direction                 (v1: 1.000)
    within_clip_share    share of embedding variance that changes within a clip,
                         i.e. what moves (the agent), not the scene                 (v1: 0.0000)
    pred_to_copy         sum_k MSE(pred_k, z_k) / sum_k MSE(z_0, z_k): < 1 means the
                         rollout beats assuming nothing moves (copy-z0 baseline)    (v1: inf, the targets never move)
    pred_to_shuffled     same MSE with true actions / with another clip's actions:
                         < 1 means the predictions use the actions                  (v1: ~1.0)
    temporal_retrieval   how often pred_k is nearest (L2) to the real z_k among the
                         clip's 6 observations (chance 1/6)                         (v1: ~0.15 by cosine)

Exit status 1 if any gate in GATES fails. Gates are conservative "is it a world model at all" checks, not targets.
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dataset import DEFAULT_DATA, DEFAULT_SPLITS, HIST, HORIZON, WorldModelDataset, to_float

BATCH = 64  # the contract's batch size

# name: (direction, threshold, description)
GATES = {
    "effective_rank": (">=", 4.0, "embedding is not (near) rank-1"),
    "top_eig_share": ("<=", 0.5, "no single direction dominates the embedding"),
    "within_clip_share": (">=", 0.05, "embedding changes when the agent moves"),
    "pred_to_copy": ("<=", 0.8, "rollout beats the copy-z0 (no dynamics) baseline"),
    "pred_to_shuffled": ("<=", 0.8, "true actions predict better than another clip's actions"),
    "temporal_retrieval": (">=", 0.3, "pred_k is nearest to the real z_k within its clip (chance 0.167)"),
}


# --------------------------------------------------------------------------------------------- metrics

def spectrum(z):
    """z [N, D] -> (participation-ratio effective rank, share of variance on the top eigenvector)."""
    z = z.double()
    zc = z - z.mean(0)
    ev = torch.linalg.eigvalsh(zc.T @ zc / max(len(z) - 1, 1)).clamp_min(0)
    total = ev.sum()
    if total <= 0:
        return 0.0, 1.0
    return float(total ** 2 / (ev ** 2).sum()), float(ev.max() / total)


def _ratio(num, den, scale):
    """num / den, or inf when den is (numerically) zero relative to the embedding scale."""
    if den <= 1e-9 * max(scale, 1e-30):
        return float("inf")
    return float(num / den)


def summarize(Z, pred, pred_shuffled, batch=BATCH):
    """Z [N, 6, D]: real-observation embeddings of o[t + 5k]; pred / pred_shuffled [N, 5, D] -> metrics dict."""
    Z, pred, pred_shuffled = (torch.as_tensor(x).double() for x in (Z, pred, pred_shuffled))
    N, K, D = Z.shape
    flat = Z.reshape(N * K, D)
    eff_rank, top_share = spectrum(flat)
    total_var = float((flat - flat.mean(0)).pow(2).sum(-1).mean())
    within_var = float((Z - Z.mean(1, keepdim=True)).pow(2).sum(-1).mean())

    target = Z[:, 1:]
    mse_pred = (pred - target).pow(2).mean((0, 2))
    mse_copy = (Z[:, :1] - target).pow(2).mean((0, 2))
    mse_shuf = (pred_shuffled - target).pow(2).mean((0, 2))
    per_dim_var = total_var / D

    # temporal retrieval: among the clip's own 6 observations, is pred_k closest to z_k?
    d = torch.cdist(pred, Z)  # [N, 5, 6]
    temporal = float((d.argmin(-1) == torch.arange(1, K)).double().mean())

    # batch retrieval (informational): among `batch` clips, is pred_k closest to its own z_k?
    hits, count = 0.0, 0
    for i in range(0, N - batch + 1, batch):
        for k in range(K - 1):
            dk = torch.cdist(pred[i:i + batch, k], target[i:i + batch, k])
            hits += float((dk.argmin(-1) == torch.arange(batch)).double().sum())
            count += batch
    return {
        "n": N,
        "effective_rank": eff_rank,
        "top_eig_share": top_share,
        "within_clip_share": within_var / total_var if total_var > 0 else 0.0,
        "pred_to_copy": _ratio(mse_pred.sum(), mse_copy.sum(), per_dim_var),
        "pred_to_shuffled": _ratio(mse_pred.sum(), mse_shuf.sum(), per_dim_var),
        "temporal_retrieval": temporal,
        "batch_retrieval": hits / count if count else float("nan"),
        "per_dim_std": float(flat.std(0).mean()),
        "mse_pred": mse_pred.tolist(),
        "mse_copy": mse_copy.tolist(),
        "mse_shuffled": mse_shuf.tolist(),
    }


def check(metrics, gates=GATES):
    """-> list of failure messages (empty when every gate passes)."""
    failures = []
    for name, (op, threshold, what) in gates.items():
        value = metrics[name]
        ok = value >= threshold if op == ">=" else value <= threshold
        if not ok or value != value:  # NaN fails
            failures.append(f"{name} = {value:.4g} (needs {op} {threshold}): {what}")
    return failures


def format_report(metrics, gates=GATES):
    lines = []
    for name, (op, threshold, what) in gates.items():
        value = metrics[name]
        ok = (value >= threshold if op == ">=" else value <= threshold) and value == value
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name:20s} {value:10.4f}   (gate {op} {threshold}: {what})")
    fmt = lambda xs: "[" + ", ".join(f"{x:.4g}" for x in xs) + "]"
    lines.append(f"  per-step MSE k=1..5   model {fmt(metrics['mse_pred'])}")
    lines.append(f"                        copy-z0 {fmt(metrics['mse_copy'])}")
    lines.append(f"                        shuffled actions {fmt(metrics['mse_shuffled'])}")
    lines.append(f"  batch retrieval (top-1 among {BATCH}, chance {1 / BATCH:.3f}) {metrics['batch_retrieval']:.3f}"
                 f" | mean per-dim std {metrics['per_dim_std']:.3f} | n = {metrics['n']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- models

def import_world_model(code_dir=None):
    """The WorldModel class from this repository, or (isolated) from another code directory such as a backup."""
    if code_dir is None:
        from world_model import WorldModel
        return WorldModel
    names = ["world_model", "encoder", "action_encoder", "predictor"]
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(Path(code_dir).resolve()))
    try:
        return importlib.import_module("world_model").WorldModel
    finally:
        sys.path.pop(0)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def load_world_model(path, code_dir=None):
    """A training checkpoint ({'world_model', 'model_config', ...}) or a raw (legacy) state dict -> eval model."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "world_model" in ckpt and isinstance(ckpt["world_model"], dict):
        state, config = ckpt["world_model"], ckpt.get("model_config", {})
    else:
        state, config = ckpt, {}
        if any(k.startswith("world_model.") for k in state):  # a full legacy JEPA state dict
            state = {k[len("world_model."):]: v for k, v in state.items() if k.startswith("world_model.")}
    model = import_world_model(code_dir)(**config)
    model.load_state_dict(state)
    return model.eval()


class TorchModel:
    def __init__(self, world_model):
        self.model = world_model.eval()

    @torch.no_grad()
    def __call__(self, frames, actions):
        return self.model(torch.as_tensor(frames), torch.as_tensor(actions)).float()


class OnnxModel:
    def __init__(self, path, threads=4):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, frames, actions):
        feed = {"frames": np.ascontiguousarray(np.asarray(frames, np.float32)),
                "actions": np.ascontiguousarray(np.asarray(actions, np.float32))}
        return torch.from_numpy(self.sess.run(None, feed)[0]).float()


def load_any(path, code_dir=None, threads=4):
    path = Path(path)
    if path.suffix == ".onnx":
        return OnnxModel(path, threads)
    return TorchModel(load_world_model(path, code_dir))


# --------------------------------------------------------------------------------------------- evaluation

def sample_clips(split="test", n=1024, seed=0, data_path=DEFAULT_DATA, splits_path=DEFAULT_SPLITS):
    """n episode-balanced clips -> (uint8 [n, 8, 64, 64, 3], float32 [n, 5, 10])."""
    ds = WorldModelDataset(split, data_path, splits_path)
    items = [ds[int(i)] for i in ds.balanced_subset(n, seed)]
    return torch.stack([c for c, _ in items]), torch.stack([a for _, a in items])


@torch.no_grad()
def evaluate(model_fn, clips_u8, actions, seed=0):
    """Contract-only evaluation. Uses full batches of 64 (the ONNX shapes are static)."""
    n = len(clips_u8) - len(clips_u8) % BATCH
    if n == 0:
        raise ValueError(f"need at least {BATCH} clips")
    g = torch.Generator().manual_seed(seed)
    Zs, preds, shufs = [], [], []
    for i in range(0, n, BATCH):
        clip = to_float(clips_u8[i:i + BATCH])  # [64, 8, 3, 64, 64]
        act = actions[i:i + BATCH].float()
        windows = [clip[:, k:k + HIST] for k in range(HORIZON + 1)]
        out = model_fn(windows[0], act)
        z = [out[:, 0]] + [model_fn(windows[k], act)[:, 0] for k in range(1, HORIZON + 1)]
        perm = torch.randperm(BATCH, generator=g)
        Zs.append(torch.stack(z, 1))
        preds.append(out[:, 1:])
        shufs.append(model_fn(windows[0], act[perm])[:, 1:])
    return summarize(torch.cat(Zs), torch.cat(preds), torch.cat(shufs))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help=".onnx file, training checkpoint, or legacy state dict")
    parser.add_argument("--code-dir", help="directory holding the WorldModel code for a legacy checkpoint")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=1024, help="clips to evaluate (multiple of 64)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--splits", default=str(DEFAULT_SPLITS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json", help="also write the metrics to this file")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model_fn = load_any(args.model, args.code_dir, args.threads)
    clips, actions = sample_clips(args.split, args.n, args.seed, args.data, args.splits)
    metrics = evaluate(model_fn, clips, actions, args.seed)
    print(f"Diagnostics for {args.model} on {metrics['n']} '{args.split}' clips:")
    print(format_report(metrics))
    if args.json:
        Path(args.json).write_text(json.dumps(metrics, indent=2))
    failures = check(metrics)
    print("\nAll gates passed." if not failures else f"\n{len(failures)} gate(s) failed.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
