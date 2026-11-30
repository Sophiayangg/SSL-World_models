"""Local stand-in for the hidden leaderboard tasks, run on any submission ONNX.

Mirrors official/evaluate.py (same ridge probes, normalization, R^2 clipping, plan ranking), but the corpus has
no state labels, so the agent's position is approximated by the centroid of pixels that differ from the episode's
static background. These pseudo-labels are used ONLY here for evaluation, never for training.

    python proxy_eval.py runs/stage1/model.onnx --split-from runs/stage1/config.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from data import load_corpus

BATCH, HIST, SKIP, HORIZON = 64, 3, 5, 5
ALPHAS = np.logspace(-2, 4, 13)


def run(sess, frames, actions):
    out = []
    for i in range(0, len(frames), BATCH):
        m = min(BATCH, len(frames) - i)
        f = np.zeros((BATCH, HIST, 3, 64, 64), np.float32); a = np.zeros((BATCH, HORIZON, 10), np.float32)
        f[:m] = frames[i:i + m].transpose(0, 1, 4, 2, 3) / 255.; a[:m] = actions[i:i + m]
        out.append(sess.run(None, {'frames': f, 'actions': a})[0][:m])
    return np.concatenate(out).astype(np.float64)


def centroid(frames, bg):
    """Sub-pixel agent position: centroid of |frame - background| over the changed pixels, weighted by how much
    each pixel changed (the agent is anti-aliased, so the weights carry sub-pixel information)."""
    d = np.abs(frames.astype(np.int16) - bg.astype(np.int16)).max(-1).astype(np.float64)
    mask = d > 30
    if not mask.any(): return np.array([np.nan, np.nan])
    m = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    m[max(ys.min() - 1, 0):ys.max() + 2, max(xs.min() - 1, 0):xs.max() + 2] = True
    w = d * m
    yy, xx = np.mgrid[:64, :64]
    return np.array([(w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()])


def build(corpus, bg, episodes, rng, per_episode=12):
    """Windows at t with frames t-10..t+25, actions a[t:t+25], centroids at t-1..t+25."""
    items = []
    for e in episodes:
        n, off = int(corpus.lengths[e]), int(corpus.offsets[e])
        if n <= 36: continue
        frames, actions = corpus.episode(e)
        for t in rng.choice(np.arange(11, n - 25), min(per_episode, n - 36), replace=False):
            pos = np.stack([centroid(frames[t + d], bg[e]) for d in (-1, 0, 5, 10, 15, 20, 25)])
            prev = np.stack([centroid(frames[t + d - 1], bg[e]) for d in (5, 10, 15, 20, 25)])
            if np.isnan(pos).any() or np.isnan(prev).any(): continue
            items.append(dict(e=e, frames=frames[t - 10:t + 26:SKIP], actions=actions[t:t + 25].reshape(5, 10),
                              pos=pos[1:], vel=pos[1] - pos[0], vel_roll=pos[2:] - prev,
                              inv_action=actions[t:t + 5].mean(0)))
    return items


def evaluate(sess, items_fit, items_test, rng):
    stack = lambda items, k: np.stack([it[k] for it in items])
    zfit = run(sess, stack(items_fit, 'frames')[:, :HIST], np.zeros((len(items_fit), 5, 10), np.float32))[:, 0]
    mu, sd = zfit.mean(0), zfit.std() + 1e-12
    norm = lambda z: (z - mu) / sd
    roll = run(sess, stack(items_test, 'frames')[:, :HIST], stack(items_test, 'actions'))
    res = {}
    for name, fit_y, test_y in (('position', stack(items_fit, 'pos')[:, 0], stack(items_test, 'pos')[:, 1:]),):
        probe = RidgeCV(alphas=ALPHAS).fit(norm(zfit), fit_y)
        r2 = [max(r2_score(test_y[:, k - 1], probe.predict(norm(roll[:, k]))), 0) for k in range(1, 6)]
        res[name] = float(np.mean(r2)); res[name + '_per_horizon'] = [round(v, 3) for v in r2]
    # velocity task as officially defined: probe fit on real z_0 -> velocity, applied to the PREDICTED z_1..z_5
    vprobe = RidgeCV(alphas=ALPHAS).fit(norm(zfit), stack(items_fit, 'vel'))
    vel_test = stack(items_test, 'vel_roll')
    r2 = [max(r2_score(vel_test[:, k - 1], vprobe.predict(norm(roll[:, k]))), 0) for k in range(1, 6)]
    res['velocity'] = float(np.mean(r2)); res['velocity_per_horizon'] = [round(v, 3) for v in r2]
    # current-frame velocity probe applied at t (encoder-only check)
    zt = norm(roll[:, 0])
    res['velocity_now'] = max(r2_score(stack(items_test, 'vel'), RidgeCV(alphas=ALPHAS).fit(norm(zfit), stack(items_fit, 'vel')).predict(zt)), 0)
    # inverse dynamics: windows at t and t+5
    def inv_feat(items):
        f = stack(items, 'frames'); zero = np.zeros((len(items), 5, 10), np.float32)
        a, b = run(sess, f[:, 0:3], zero)[:, 0], run(sess, f[:, 1:4], zero)[:, 0]
        return np.concatenate([a, b - a], 1)
    xf, xt = inv_feat(items_fit), inv_feat(items_test)
    m2, s2 = xf.mean(0), xf.std() + 1e-12
    probe = RidgeCV(alphas=ALPHAS).fit((xf - m2) / s2, stack(items_fit, 'inv_action'))
    res['inverse'] = max(float(r2_score(stack(items_test, 'inv_action'), probe.predict((xt - m2) / s2))), 0)
    # plan: true sequence vs 5 with 1-2 groups swapped + 2 from other windows; goal = window ending at t+25
    goals = run(sess, stack(items_test, 'frames')[:, 5:8], np.zeros((len(items_test), 5, 10), np.float32))[:, 0]
    cands, answers = [], []
    for i, it in enumerate(items_test):
        c = [it['actions']]
        for j in range(5):
            a = it['actions'].copy()
            for _ in range(1 + j % 2):
                p, q = rng.choice(5, 2, replace=False); a[[p, q]] = a[[q, p]]
            c.append(a)
        for j in rng.choice(len(items_test), 2): c.append(items_test[j]['actions'])
        perm = rng.permutation(8); cands.append(np.stack(c)[perm]); answers.append(int(np.argmin(perm)))
    cands = np.stack(cands)
    z = run(sess, np.repeat(stack(items_test, 'frames')[:, :HIST], 8, 0), cands.reshape(-1, 5, 10))[:, HORIZON]
    dist = ((z.reshape(len(items_test), 8, -1) - goals[:, None]) ** 2).sum(-1)
    best = dist <= dist.min(1, keepdims=True) * (1 + 1e-6) + 1e-12
    res['plan'] = float((best[np.arange(len(answers)), answers] / best.sum(1)).mean())
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('models', nargs='+')
    p.add_argument('--corpus', default='corpus')
    p.add_argument('--split-from', required=True, help='config.json with validation_episodes')
    p.add_argument('--split-key', default='validation_episodes', help='or test_episodes')
    p.add_argument('--out')
    a = p.parse_args()
    corpus = load_corpus(a.corpus)
    bg = np.load(Path(a.corpus) / 'backgrounds.npy')
    val = np.array(json.load(open(a.split_from))[a.split_key])
    env_of = np.where(bg[val].reshape(len(val), -1).mean(1) > 180, 'wall', 'point_maze')
    data = {}
    for env in ('point_maze', 'wall'):
        eps = val[env_of == env]; half = len(eps) // 2
        rng = np.random.default_rng(0)
        data[env] = (build(corpus, bg, eps[:half], rng), build(corpus, bg, eps[half:], rng))
        print(f'{env}: {len(eps)} episodes, fit {len(data[env][0])} / test {len(data[env][1])} windows', flush=True)
    results = {}
    for path in a.models:
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 4; opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])
        results[path] = {env: evaluate(sess, *data[env], np.random.default_rng(1)) for env in data}
        print(path, json.dumps(results[path], indent=1), flush=True)
    if a.out: Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
