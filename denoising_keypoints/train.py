"""Train the world model: denoising reconstruction with agent keypoints.

Encoder gradients come only from reconstruction, all with pixel targets:
  rec_now   decode(z_0)                       -> the clean window it was encoded from (input has noise added)
  rec_pred  decode(predictor rollout of z_0)  -> the clean *future* window k
  fg_now / fg_pred  keypoints of z_0 / of the rollout -> the agent dot map of that frame
Image losses are foreground-weighted: pixels that differ from the episode's median background (the agent) count
--fg-weight times more, because plain MSE lets a tiny agent be dropped entirely.

The predictor additionally gets latent losses on a rollout from a *detached* z_0 toward *detached* real
embeddings (variance-scaled MSE + InfoNCE), so predictions land in the same space as z[:,0]. Those terms cannot
reach the encoder, so the representation itself is still reconstruction-only SSL.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import load_corpus
import world_model
from world_model import WorldModel, Decoders as Decoder, keypoints_of, HIST, HORIZON, SKIP, BATCH, SIZE

ROOT = Path(__file__).resolve().parent
BACK, FWD = (HIST - 1) * SKIP, HORIZON * SKIP


def backgrounds(corpus, cache):
    """Per-episode median frame = static background (the agent moves, so it is voted out)."""
    if cache.exists():
        return np.load(cache)
    out = np.empty((len(corpus), 64, 64, 3), np.uint8)
    for e in range(len(corpus)):
        out[e] = np.median(corpus.episode(e)[0], 0).astype(np.uint8)
    np.save(cache, out)
    return out


class Sampler:
    def __init__(self, frames, actions, offsets, lengths, bg, episodes, seed):
        self.frames, self.actions, self.offsets, self.lengths, self.bg = frames, actions, offsets, lengths, bg
        self.episodes = np.array([e for e in episodes if lengths[e] > BACK + FWD])
        self.rng = np.random.default_rng(seed)

    def batch(self, n, episodes=None, times=None):
        e = self.episodes[self.rng.integers(len(self.episodes), size=n)] if episodes is None else episodes
        if times is None:
            times = BACK + (self.rng.random(n) * (self.lengths[e] - BACK - FWD)).astype(np.int64)
        start = self.offsets[e] + times
        rows = torch.from_numpy(start[:, None] + np.arange(-BACK, FWD + 1, SKIP))
        frames = self.frames[rows].permute(0, 1, 4, 2, 3).float() / 255              # [n, 8, 3, 64, 64]
        acts = self.actions[torch.from_numpy(start[:, None] + np.arange(FWD))].reshape(n, HORIZON, 2 * SKIP)
        bg = self.bg[torch.from_numpy(e)].permute(0, 3, 1, 2).float() / 255          # [n, 3, 64, 64]
        return frames, acts, bg


def windows(frames):
    return torch.stack([frames[:, k:k + HIST] for k in range(HORIZON + 1)], 1)     # [n, 6, 3, 3, 64, 64]


def agent_mask(frames, bg):
    return ((frames - bg[:, None]).abs().amax(2) > .12).float()                     # [n, 8, 64, 64]


def fg_weights(frames, bg, fg_weight):
    mask = F.max_pool2d(agent_mask(frames, bg), 3, 1, 1)
    return 1 + fg_weight * windows(mask[:, :, None])[:, :, :, 0]                    # [n, 6, 3, 64, 64]


def fg_loss(decoder, z, target, pos_weight):
    """Redraw each frame's agent mask (32x32) from the keypoint dims of z; target [n, 3, 32, 32]."""
    logits = decoder.fg(keypoints_of(z))
    return F.binary_cross_entropy_with_logits(logits, target.reshape(-1, 1, 32, 32),
                                              pos_weight=torch.tensor(pos_weight, device=z.device))


def weighted_mse(pred, target, w):
    return ((pred - target).square() * w[:, :, None]).mean() / w.mean()


def info_nce(pred, target, temperature=.1):
    logits = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T / temperature
    return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))


def plan_loss(model, target, acts, gen=None, temperature=.05):
    """Predictor-only action ranking (target is detached, so nothing reaches the encoder).

    From the same start z_0, roll out the true action sequence and 7 wrong ones (3 random reorderings of the
    5 action groups, 2 single swaps, 2 sequences from other samples). The true one should land closest to the
    real z_5 in plain squared distance -- exactly how the planning task picks a candidate.
    """
    n, dev = len(acts), acts.device
    rand = lambda *s: torch.rand(*s, generator=gen).to(dev)
    rows = torch.arange(n, device=dev)[:, None]
    cands = [acts]
    for _ in range(3):
        cands.append(acts[rows, rand(n, HORIZON).argsort(1)])
    for _ in range(2):
        idx = torch.arange(HORIZON, device=dev).repeat(n, 1)
        p = (rand(n) * HORIZON).long(); q = (p + 1 + (rand(n) * (HORIZON - 1)).long()) % HORIZON
        idx[rows[:, 0], p], idx[rows[:, 0], q] = q, p
        cands.append(acts[rows, idx])
    for j in (1, 2):
        cands.append(acts.roll(j, 0))
    cands = torch.stack(cands, 1)                                                    # [n, 8, 5, 10]
    c = cands.shape[1]
    start = target[:, 0, None].expand(-1, c, -1).reshape(n * c, -1)
    z5 = model.rollout(start, cands.reshape(n * c, HORIZON, -1))[:, HORIZON].reshape(n, c, -1)
    d = (z5 - target[:, None, HORIZON]).square().mean(-1) / target.flatten(0, 1).var(0).mean().clamp_min(1e-8)
    # Fixed temperature: an adaptive one (d / mean d) let the predictor push every rollout far off the encoder's
    # space while keeping the true one relatively closest, which destroyed the position probes (runs 9492611/13).
    logits = -d / temperature
    zeros = torch.zeros(n, dtype=torch.long, device=dev)
    return F.cross_entropy(logits, zeros), (d.argmin(1) == 0).float().mean()


def losses(model, decoder, frames, acts, bg, args, gen=None):
    n = len(frames)
    clean = windows(frames)                                                          # [n, 6, 3, 3, 64, 64]
    w = fg_weights(frames, bg, args.fg_weight)
    noise = torch.randn(clean.shape, generator=gen).to(clean.device) if gen is not None else torch.randn_like(clean)
    noisy = (clean + args.noise_std * noise).clamp(0, 1)
    # Only z_0 is decoded, so only it needs encoder gradients; the future windows are latent targets only.
    z0 = model.encoder(noisy[:, 0])
    with torch.no_grad():
        zf = model.encoder(noisy[:, 1:].flatten(0, 1)).reshape(n, HORIZON, -1)
    z = torch.cat([z0[:, None], zf], 1)
    idx = torch.arange(n)
    rec_now = weighted_mse(decoder(z0), clean[:, 0], w[:, 0])
    small = windows(F.avg_pool2d(agent_mask(frames, bg), 2)[:, :, None])[:, :, :, 0]   # [n, 6, 3, 32, 32]
    fg_now = fg_loss(decoder, z0, small[:, 0], args.fg_pos_weight)
    # Future-frame reconstruction from the rollout (gradient reaches encoder through z_0).
    pred = model.rollout(z[:, 0], acts)
    k_pred = torch.randint(1, HORIZON + 1, (n,), generator=gen)
    k_far = torch.full((n,), HORIZON)
    rec_pred = (weighted_mse(decoder(pred[idx, k_pred]), clean[idx, k_pred], w[idx, k_pred])
                + weighted_mse(decoder(pred[idx, k_far]), clean[idx, k_far], w[idx, k_far])) / 2
    fg_pred = (fg_loss(decoder, pred[idx, k_pred], small[idx, k_pred], args.fg_pos_weight)
               + fg_loss(decoder, pred[idx, k_far], small[idx, k_far], args.fg_pos_weight)) / 2
    # Predictor-only latent alignment (detached inputs and targets: never reaches the encoder).
    target = z.detach()
    pred_d = model.rollout(target[:, 0], acts)[:, 1:]
    scale = target.flatten(0, 1).var(0).clamp_min(1e-6)
    lat = ((pred_d - target[:, 1:]).square() / scale).mean()
    nce = sum(info_nce(pred_d[:, k], target[:, k + 1]) for k in range(HORIZON)) / HORIZON
    plan, plan_acc = plan_loss(model, target, acts, gen, args.plan_temp)
    total = (args.rec_weight * (rec_now + rec_pred) + args.kp_weight * (fg_now + fg_pred) + lat
             + args.nce_weight * nce + args.plan_weight * plan)
    raw = (pred_d - target[:, 1:]).square().mean((0, 2))
    persist = (target[:, :1] - target[:, 1:]).square().mean((0, 2))
    return total, dict(total=total.item(), rec_now=rec_now.item(), rec_pred=rec_pred.item(), fg_now=fg_now.item(), fg_pred=fg_pred.item(), lat=lat.item(), nce=nce.item(),
                       pred_over_persist=(raw.sum() / persist.sum()).item(), plan=plan.item(), plan_acc=plan_acc.item())


@torch.no_grad()
def preview(model, decoder, frames, acts, path):
    clean = windows(frames[:6])
    z = model.encoder(clean[:, 0])
    pred = model.rollout(z, acts[:6])
    rows = [clean[:, 0, -1], decoder(z)[:, -1]]
    for k in (1, 3, 5):
        rows += [clean[:, k, -1], decoder(pred[:, k])[:, -1]]
    canvas = Image.new('RGB', (6 * 64, len(rows) * 64))
    for r, images in enumerate(rows):
        for c, x in enumerate(images.clamp(0, 1).cpu()):
            canvas.paste(Image.fromarray((x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)), (c * 64, r * 64))
    canvas.save(path)


def export(model, path):
    model = model.eval().cpu()
    frames, actions = torch.rand(BATCH, HIST, 3, SIZE, SIZE), torch.randn(BATCH, HORIZON, 2 * SKIP)
    torch.onnx.export(model, (frames, actions), str(path), input_names=['frames', 'actions'], output_names=['z'],
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 4; opts.inter_op_num_threads = 1  # avoid thread pinning on shared nodes
    out = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider']).run(
        None, {'frames': frames.numpy(), 'actions': actions.numpy()})[0]
    with torch.no_grad():
        ref = model(frames, actions).numpy()
    # float32 rounding through 5 rollout steps gives ~1e-3 noise; only fail on a real export bug
    err = np.abs(out - ref).max() / (np.abs(ref).max() + 1e-8)
    print(f'ONNX vs PyTorch max relative error: {err:.2e}', flush=True)
    if err > 1e-2: raise RuntimeError('ONNX export does not match PyTorch')
    result = subprocess.run([sys.executable, str(ROOT / 'official' / 'test_submission.py'), str(path)],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (path.parent / 'submission_validation.txt').write_text(result.stdout)
    print(result.stdout[-1500:], flush=True)
    return result.returncode == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', default='corpus')
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--dim', type=int, default=256)
    p.add_argument('--fg-weight', type=float, default=50.)
    p.add_argument('--noise-std', type=float, default=.05)
    p.add_argument('--rec-weight', type=float, default=1.)
    p.add_argument('--nce-weight', type=float, default=.2)
    p.add_argument('--kp-weight', type=float, default=.1, help='agent-foreground reconstruction weight')
    p.add_argument('--kp-scale', type=float, default=4., help='multiplier on keypoint coordinates inside z')
    p.add_argument('--plan-weight', type=float, default=0., help='predictor-only action-ranking loss weight')
    p.add_argument('--plan-temp', type=float, default=.05, help='fixed temperature on normalized squared distance')
    p.add_argument('--fg-pos-weight', type=float, default=30., help='BCE weight of agent pixels in that target')
    p.add_argument('--test-fraction', type=float, default=0., help='held-out test videos, scored only after training')
    p.add_argument('--init-from', help='checkpoint.pt of an earlier run to continue training from')
    p.add_argument('--val-fraction',type=float, default=.1, help='0 = train on all episodes (final fit)')
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    world_model.KP_SCALE = args.kp_scale
    torch.manual_seed(args.seed); torch.set_num_threads(args.threads); torch.backends.nnpack.set_flags(False) if args.device == 'cpu' else None
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus(args.corpus)
    t0 = time.time()
    bg = backgrounds(corpus, Path(args.corpus) / 'backgrounds.npy')
    print(f'backgrounds ready ({time.time() - t0:.0f}s); loading frames into RAM...', flush=True)
    frames = torch.from_numpy(np.ascontiguousarray(corpus.frames))
    actions = torch.from_numpy(np.ascontiguousarray(corpus.actions))
    bg_t = torch.from_numpy(bg)
    order = np.random.default_rng(42).permutation(len(corpus))
    n_val, n_test = int(len(corpus) * args.val_fraction), int(len(corpus) * args.test_fraction)
    # same shuffled order as before: validation = first n_val videos (unchanged), test = the next n_test, train = rest
    val_ids, test_ids = np.sort(order[:n_val]), np.sort(order[n_val:n_val + n_test])
    train_ids = np.sort(order[n_val + n_test:])
    print(f'split by video: {len(train_ids)} train / {len(val_ids)} validation / {len(test_ids)} test', flush=True)
    train = Sampler(frames, actions, corpus.offsets, corpus.lengths, bg_t, train_ids, args.seed)
    val = Sampler(frames, actions, corpus.offsets, corpus.lengths, bg_t, val_ids if n_val else train_ids, 1234)
    val_batch = val.batch(256)
    (out / 'config.json').write_text(json.dumps(dict(vars(args), train_episodes=train_ids.tolist(),
                                                     validation_episodes=val_ids.tolist(),
                                                     test_episodes=test_ids.tolist()), indent=1))

    model, decoder = WorldModel(args.dim), Decoder(args.dim)
    act = actions[torch.from_numpy(np.concatenate([np.arange(corpus.offsets[e], corpus.offsets[e + 1]) for e in train_ids]))]
    model.predictor.action_mean.copy_(act.mean(0)); model.predictor.action_std.copy_(act.std(0).clamp_min(1e-3))
    if args.init_from:  # continue training an earlier run (same architecture), with a fresh LR schedule
        ckpt = torch.load(args.init_from, map_location='cpu')
        model.load_state_dict(ckpt['model']); decoder.load_state_dict(ckpt['decoder'])
        print(f'initialized from {args.init_from} (trained {ckpt["step"]} steps)', flush=True)
    dev = torch.device(args.device)
    model.to(dev); decoder.to(dev)
    params = list(model.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * .5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    history, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        model.train(); decoder.train()
        f, a, b = (x.to(dev) for x in train.batch(args.batch_size))
        loss, parts = losses(model, decoder, f, a, b, args)
        if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval(); decoder.eval()
            with torch.no_grad():
                g = torch.Generator().manual_seed(7)
                vparts = [losses(model, decoder, *(x[i:i + 64].to(dev) for x in val_batch), args, g)[1]
                          for i in range(0, 256, 64)]
            v = {k: float(np.mean([d[k] for d in vparts])) for k in vparts[0]}
            row = dict(step=step, sec=round(time.time() - t0), lr=sched.get_last_lr()[0],
                       train={k: round(x, 5) for k, x in parts.items()}, val={k: round(x, 5) for k, x in v.items()})
            history.append(row); print(json.dumps(row), flush=True)
            (out / 'history.json').write_text(json.dumps(history, indent=1))
            torch.save(dict(model=model.state_dict(), decoder=decoder.state_dict(), dim=args.dim, step=step), out / 'checkpoint.pt')
            preview(model, decoder, *(x[:6].to(dev) for x in val_batch[:2]), out / 'preview.png')
    # Final losses on equal-size samples of each split. The test videos are used only here, after training.
    model.eval(); decoder.eval(); final = {}
    for name, ids in (('train', train_ids), ('validation', val_ids), ('test', test_ids)):
        if not len(ids): continue
        smp = Sampler(frames, actions, corpus.offsets, corpus.lengths, bg_t, ids, 4321)
        fb, g = smp.batch(1024), torch.Generator().manual_seed(7)
        with torch.no_grad():
            parts = [losses(model, decoder, *(x[i:i + 64].to(dev) for x in fb), args, g)[1] for i in range(0, 1024, 64)]
        final[name] = {k: round(float(np.mean([d[k] for d in parts])), 5) for k in parts[0]}
    (out / 'final_losses.json').write_text(json.dumps(final, indent=1))
    keys = list(next(iter(final.values())))
    print('FINAL LOSSES (1024 windows per split)\n' + 'loss'.ljust(18) + ''.join(n.rjust(12) for n in final), flush=True)
    for k in keys:
        print(k.ljust(18) + ''.join(f'{final[n][k]:12.5f}' for n in final), flush=True)
    ok = export(model, out / 'model.onnx')
    print('official validator passed' if ok else 'VALIDATOR FAILED', flush=True)


if __name__ == '__main__':
    main()
