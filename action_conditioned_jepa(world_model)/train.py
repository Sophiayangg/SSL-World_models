"""Train the action-conditioned JEPA world model.

    python train.py --out-dir runs/debug                      # defaults below
    python train.py --out-dir runs/ema --ema                  # A/B: EMA target encoder

Writes <out-dir>/best.pth (lowest validation InfoNCE), <out-dir>/last.pth and <out-dir>/history.jsonl.
Every validation also prints the diagnostics gates (collapse, action sensitivity, copy-z0 baseline).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from dataset import DEFAULT_DATA, DEFAULT_SPLITS, WorldModelDataset, to_float
from diagnostics import check, format_report, summarize
from jepa import JEPA
from world_model import WorldModel


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--splits", default=str(DEFAULT_SPLITS))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.01, help="final lr = lr * this (cosine)")
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--readout-dim", type=int, default=32)
    p.add_argument("--pred-weight", type=float, default=25.0)
    p.add_argument("--nce-weight", type=float, default=1.0)
    p.add_argument("--ema", action="store_true", help="take prediction targets from an EMA target encoder")
    p.add_argument("--ema-momentum", type=float, default=0.996)
    p.add_argument("--abort-step", type=int, default=6000,
                   help="stop early if, at a validation from this step on, the embedding still ignores the agent "
                        "(within-clip share < 0.01): the v1 failure mode. 0 disables.")
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-size", type=int, default=2048)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true", help="disable bf16 autocast on CUDA")
    return p.parse_args()


def param_groups(model, weight_decay):
    """No weight decay on biases, norms and the positional embedding."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (decay if param.ndim >= 2 and not name.endswith("pos_embed") else no_decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_factor(step, warmup, total, min_ratio):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, device, amp, seed=0):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    totals, batches = {}, 0
    Zs, preds, shufs = [], [], []
    for clip, actions in loader:
        clip = to_float(clip.to(device, non_blocking=True))
        actions = actions.to(device, non_blocking=True)
        loss, metrics, out = model(clip, actions, amp=amp)
        perm = torch.randperm(len(actions), generator=g).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            shuffled = model.world_model.rollout(out["Z"][:, 0], actions[perm])[:, 1:]
        for name, value in {"loss": loss, **metrics}.items():
            totals[name] = totals.get(name, 0.0) + value.item()
        batches += 1
        Zs.append(out["Z"].cpu())
        preds.append(out["pred"].cpu())
        shufs.append(shuffled.float().cpu())
    model.train()
    result = {name: value / batches for name, value in totals.items()}
    result.update(summarize(torch.cat(Zs), torch.cat(preds), torch.cat(shufs)))
    return result


def save(path, model, args, step, val):
    torch.save({
        "world_model": model.world_model.state_dict(),
        "model_config": {"embed_dim": args.embed_dim, "readout_dim": args.readout_dim},
        "train_config": {k: v for k, v in vars(args).items()},
        "step": step,
        "val": val,
    }, path)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Device:", device, "| bf16 autocast:", amp, "| config:", json.dumps(vars(args)), flush=True)

    train_ds = WorldModelDataset("train", args.data, args.splits)
    val_ds = WorldModelDataset("val", args.data, args.splits)
    sampler = WeightedRandomSampler(
        train_ds.weights, num_samples=args.steps * args.batch_size, replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda",
                     drop_last=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, sampler=sampler, **loader_kw)
    # Fixed, episode-balanced, shuffled validation subset: every batch mixes episodes and both scenes,
    # so validation losses are comparable to training ones.
    val_loader = DataLoader(Subset(val_ds, val_ds.balanced_subset(args.val_size, seed=0)), shuffle=False,
                            **loader_kw)
    print(f"train windows {len(train_ds)} | val subset {args.val_size} of {len(val_ds)}", flush=True)

    world_model = WorldModel(embed_dim=args.embed_dim, readout_dim=args.readout_dim)
    model = JEPA(world_model, use_ema=args.ema, pred_weight=args.pred_weight, nce_weight=args.nce_weight).to(device)
    n_params = sum(p.numel() for p in model.world_model.parameters())
    print(f"world model parameters {n_params:,} (~{n_params * 4 / 2**20:.1f} MiB float32)", flush=True)

    optimizer = torch.optim.AdamW(param_groups(model.world_model, args.weight_decay), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, args.warmup, args.steps, args.min_lr_ratio))

    best = float("inf")
    running, since = {}, 0
    start = time.time()
    history = open(out_dir / "history.jsonl", "a")
    model.train()

    for step, (clip, actions) in enumerate(train_loader, start=1):
        clip = to_float(clip.to(device, non_blocking=True))
        actions = actions.to(device, non_blocking=True)

        loss, metrics, _ = model(clip, actions, amp=amp)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.world_model.parameters(), args.clip_grad)
        optimizer.step()
        scheduler.step()
        model.update_target_encoder(args.ema_momentum)

        for name, value in {"loss": loss.detach(), "grad_norm": grad_norm, **metrics}.items():
            running[name] = running.get(name, 0.0) + value
        since += 1

        if step % args.log_every == 0 or step == args.steps:
            avg = {name: (value / since).item() for name, value in running.items()}
            if not math.isfinite(avg["loss"]):
                raise RuntimeError(f"non-finite loss at step {step}: {avg}")
            elapsed = time.time() - start
            eta = elapsed / step * (args.steps - step)
            print(f"step {step}/{args.steps} | lr {scheduler.get_last_lr()[0]:.2e} | "
                  + " | ".join(f"{k} {v:.4f}" for k, v in avg.items())
                  + f" | {elapsed / step:.3f}s/step, eta {eta / 60:.0f} min", flush=True)
            history.write(json.dumps({"step": step, "split": "train", **avg}) + "\n")
            running, since = {}, 0

        if step % args.val_every == 0 or step == args.steps:
            val = evaluate(model, val_loader, device, amp)
            failures = check(val)
            print(f"\n== validation @ step {step} | loss {val['loss']:.4f} | pred {val['prediction']:.5f} | "
                  f"var {val['variance']:.4f} | cov {val['covariance']:.4f} | var_t {val['variance_t']:.4f} | "
                  f"cov_t {val['covariance_t']:.4f} | nce {val['contrastive']:.4f}", flush=True)
            print(format_report(val), flush=True)
            history.write(json.dumps({"step": step, "split": "val", **val}) + "\n")
            history.flush()
            save(out_dir / "last.pth", model, args, step, val)
            if val["contrastive"] < best:
                best = val["contrastive"]
                save(out_dir / "best.pth", model, args, step, val)
                print(f"   new best (val InfoNCE {best:.4f}) -> {out_dir / 'best.pth'}", flush=True)
            print(f"   gates: {'all passed' if not failures else f'{len(failures)} failing'}\n", flush=True)
            if args.abort_step and step >= args.abort_step and val["within_clip_share"] < 0.01:
                print(f"ABORT: at step {step} the embedding still ignores the agent (within-clip share "
                      f"{val['within_clip_share']:.4f} < 0.01). Stopping instead of spending the remaining "
                      f"{args.steps - step} steps; checkpoints so far are in {out_dir}.", flush=True)
                break

    history.close()
    print(f"Training complete in {(time.time() - start) / 60:.1f} min. Best val InfoNCE {best:.4f}.", flush=True)


if __name__ == "__main__":
    main()
