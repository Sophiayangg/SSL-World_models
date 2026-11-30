"""Plot train vs validation loss curves from one or more history.json files (later files continue the earlier ones,
e.g. stage 1 then stage 2). Uses only PIL, so it runs without matplotlib.

    python plot_history.py curves.png runs_oscar/split80/history.json runs_oscar/split80_cont/history.json
"""
import json
import sys

from PIL import Image, ImageDraw, ImageFont

PANELS = [('total', 'total loss'), ('rec_now', 'rec_now (current frame)'), ('rec_pred', 'rec_pred (future frames)'),
          ('fg_pred', 'fg_pred (future dot map)'), ('lat', 'lat (predictor vs real future z)'),
          ('plan_acc', 'plan accuracy (higher = better)')]
TRAIN, VAL, GRID, INK = (150, 170, 220), (220, 90, 40), (225, 225, 225), (40, 40, 40)
W, H, PAD = 560, 360, 60


def font(size):
    for name in ('Arial.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf', 'DejaVuSans.ttf'):
        try: return ImageFont.truetype(name, size)
        except OSError: pass
    return ImageFont.load_default()


def panel(rows, key, title, boundaries):
    img = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(img); f, fs = font(16), font(12)
    xs = [r['step'] for r in rows]
    series = {'train (one batch)': ([r['train'][key] for r in rows], TRAIN), 'validation': ([r['val'][key] for r in rows], VAL)}
    vals = [v for s, _ in series.values() for v in s]
    lo, hi = min(vals), max(vals); lo, hi = lo - .05 * (hi - lo), hi + .05 * (hi - lo) + 1e-12
    X = lambda s: PAD + (s - xs[0]) / (xs[-1] - xs[0]) * (W - PAD - 20)
    Y = lambda v: H - PAD + 10 - (v - lo) / (hi - lo) * (H - PAD - 40)
    for i in range(5):  # y grid + labels
        v = lo + (hi - lo) * i / 4; y = Y(v)
        d.line([(PAD, y), (W - 20, y)], GRID); d.text((4, y - 7), f'{v:.4g}', INK, fs)
    for s in sorted({xs[0], xs[-1], *(boundaries or [(xs[0] + xs[-1]) // 2])}):
        d.text((X(s) - 15, H - PAD + 16), f'{s // 1000}k', INK, fs)
    for b in boundaries:
        d.line([(X(b), 30), (X(b), H - PAD + 10)], (120, 120, 120), 1)
        d.text((X(b) + 4, 32), 'stage 2 starts', (120, 120, 120), fs)
    for name, (ys, col) in series.items():
        d.line([(X(s), Y(v)) for s, v in zip(xs, ys)], col, 3 if name == 'validation' else 2)
    d.text((PAD, 6), title, INK, f)
    lx = W - 190
    for i, (name, (_, col)) in enumerate(series.items()):
        d.line([(lx, 14 + 16 * i), (lx + 20, 14 + 16 * i)], col, 3); d.text((lx + 26, 7 + 16 * i), name, INK, fs)
    d.text((W // 2 - 30, H - 22), 'training step', INK, fs)
    return img


def main():
    out, files = sys.argv[1], sys.argv[2:]
    rows, boundaries, offset = [], [], 0
    for i, path in enumerate(files):
        h = json.load(open(path))
        if i: boundaries.append(offset)
        rows += [dict(r, step=r['step'] + offset) for r in h]
        offset = rows[-1]['step']
    keys = [(k, t) for k, t in PANELS if k in rows[0]['val']]
    cols = 2; grid = Image.new('RGB', (W * cols, H * ((len(keys) + 1) // cols)), 'white')
    for i, (k, t) in enumerate(keys):
        grid.paste(panel(rows, k, t, boundaries), ((i % cols) * W, (i // cols) * H))
    grid.save(out); print('saved', out)


if __name__ == '__main__':
    main()
