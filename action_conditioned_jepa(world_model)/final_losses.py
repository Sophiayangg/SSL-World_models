"""Final train / validation / test losses of a trained checkpoint (the numbers in README.md).

    python final_losses.py --ckpt runs/9319638/best.pth --data ../train.npz --out model/final_losses.json

Every split is scored the same way the training run scored validation: a fixed, episode-balanced subset of 2,048
clips (seed 0), batches of 128, the full training objective (jepa.JEPA) plus the diagnostics. Here it runs in
float32 on the CPU (training used bf16 autocast on the GPU, so numbers differ slightly from the training log).
The objective's VCReg and InfoNCE terms depend on the batch, so compare splits with each other, not with other methods.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from dataset import DEFAULT_DATA, DEFAULT_SPLITS, WorldModelDataset
from jepa import JEPA
from train import evaluate
from world_model import WorldModel

LOSSES = ["loss", "prediction", "variance", "covariance", "variance_t", "covariance_t", "contrastive"]
METRICS = ["effective_rank", "within_clip_share", "pred_to_copy", "pred_to_shuffled", "temporal_retrieval",
           "batch_retrieval"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="training checkpoint (best.pth / last.pth)")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--splits", default=str(DEFAULT_SPLITS))
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out", help="write the results to this JSON file")
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = ckpt["train_config"]
    world_model = WorldModel(**ckpt["model_config"])
    world_model.load_state_dict(ckpt["world_model"])
    model = JEPA(world_model, pred_weight=cfg["pred_weight"], nce_weight=cfg["nce_weight"])

    results = {"checkpoint": args.ckpt, "step": ckpt["step"], "n": args.n, "batch_size": args.batch_size,
               "precision": "float32 (CPU)"}
    for split in ("train", "val", "test"):
        ds = WorldModelDataset(split, args.data, args.splits)
        loader = DataLoader(Subset(ds, ds.balanced_subset(args.n, seed=0)), batch_size=args.batch_size,
                            shuffle=False, drop_last=True)
        r = evaluate(model, loader, torch.device("cpu"), amp=False)
        results[split] = {k: r[k] for k in LOSSES + METRICS}
        print(f"{split:5s} " + " | ".join(f"{k} {r[k]:.4g}" for k in LOSSES + METRICS), flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
