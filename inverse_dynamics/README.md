# Method 2: Inverse Dynamics (JEPA-style)

Leaderboard score: **1.0691** (reference model = 1.0). The 30k-step run (ViT, patch 4, inverse dynamics, see Results) scored best on the leaderboard.

A small transformer encoder (ViT) maps a stack of context frames to a 256-dimensional embedding. A residual MLP predictor rolls that embedding forward under the recorded actions. Everything is trained jointly, end to end, with a JEPA-style latent prediction loss, VCReg and InfoNCE regularisers, and an auxiliary **inverse-dynamics** objective that makes embeddings carry action-relevant information. No pixel reconstruction is used.

## Folder contents

| Path | What it is |
|---|---|
| `train_inv.py` | Training, local evaluation, and ONNX export (this method) |
| `<out>.onnx` | Exported encoder + predictor (the inverse-dynamics head is removed) |
| `<out>.report.json` | Train / val / test metrics, periodic history, and the run config |

## How it works

### Data

- **Input window:** `HIST` frames of 64×64 RGB, `SKIP` steps apart, ending at `t`.
- **Actions:** the next `HORIZON * SKIP` two-dimensional actions, grouped into `HORIZON` blocks of shape `[SKIP, 2]`, flattened to `[HORIZON, 2*SKIP]`.
- **Forecast targets:** `HORIZON` further windows ending at `t+SKIP, t+2·SKIP, ...`. All windows stay within a single episode.
- **Sampling:** every episode is drawn equally often, regardless of its length.
- **Splits:** episodes are split into train / validation / test (`--val-frac`, `--test-frac`, default 0.1 each) using a fixed `--split-seed`, so every run sees the same split. `--final` disables the holdout and trains on every episode.

### Model

| Part | Details |
|---|---|
| Encoder (`--encoder vit`, default) | The `HIST` frames are stacked on channels, cut into `--patch`×`--patch` patches (default 4, giving 256 tokens), and linearly embedded with a strided conv. A learned `[CLS]` token and learned position embeddings are added. A pre-norm transformer (width 192, depth 4, 3 heads, MLP ratio 4) processes the tokens, and the `[CLS]` output is projected to D = 256. LayerNorm only, so every sample is encoded independently (the evaluator requires this). Attention uses plain matmul and softmax so the ONNX export is dependable. |
| Encoder (`--encoder cnn`) | The baseline CNN (four stride-2 convs with GroupNorm), kept for comparison. |
| Predictor | A residual one-step dynamics model in latent space: `z' = z + MLP([z, a])`, with hidden size 512. It is applied `HORIZON` times. |
| Inverse-dynamics head | An MLP over `[z_k, z_{k+1}]` that predicts the `SKIP` actions between them. Training only; deleted before export. |

The ONNX takes clean frames `[BATCH, HIST, 3, 64, 64]` and actions `[BATCH, HORIZON, 2*SKIP]`. Its output `[BATCH, HORIZON+1, 256]` contains the current embedding followed by `HORIZON` forecasts. The exported model has roughly 2.4M parameters (about 9 MiB as float32, under the 20 MiB limit); the exact count is printed at startup.

### Training objectives

The encoder and predictor are trained together in a single stage. The targets are the embeddings of the actual future windows, produced by the same encoder (no EMA or stop-gradient), so the regularisers below are what prevent collapse.

| Term | Weight | Purpose |
|---|---|---|
| Latent prediction MSE | 25 | Predicted embeddings must match the embeddings of the real future windows. |
| VCReg on embeddings | 1 | Keeps embedding dimensions varied and decorrelated (`std_coeff=25`, `cov_coeff=1`). |
| VCReg on temporal deviation | 1 | The same penalty on each embedding minus its clip's mean. It forces the content that changes over time (for example, where the agent is) to vary, which the first term alone can satisfy by separating scenes. |
| InfoNCE (τ = 0.1) | 1 | Each prediction must pick out its own target among the batch. Unlike the MSE it is scale-free, so the model cannot cheat by shrinking a whole scene to one point. |
| Inverse dynamics, real part | `--inv-weight` (1.0) | The head sees embeddings of two neighbouring real frames and must predict the actions in between. Trains the head **and the encoder**. |
| Inverse dynamics, predictor part | `--inv-pred-weight` (0.5), ramped over `--inv-warmup` (1000) steps | A one-step prediction from the real `z_k` and the real action must decode back to that action under a **frozen copy** of the head. Trains the **predictor only**. |

Because the head only ever learns from real embedding pairs, the predictor cannot satisfy the predictor part by stamping an action code onto its output; it has to produce transitions that look like real ones. The ramp keeps this term quiet while the head is still poor.

Optimisation: AdamW (lr 3e-4, weight decay 1e-4), cosine schedule, 6000 steps, batch size 128, bf16 mixed precision when CUDA is available.

### Ablations

| Flag | Effect |
|---|---|
| `--inv-pred-weight 0` | Real inverse-dynamics part only |
| `--inv-weight 0` | No inverse dynamics at all (baseline JEPA objective) |
| `--encoder cnn` | Baseline CNN encoder instead of the ViT |
| `--patch 8` | Fewer tokens, about 4× faster, but coarser on small objects |

## Local metrics

The real tasks are hidden, so training reports three scale-free proxies, computed per horizon on a fixed sample of windows:

- **skill_k** is `1 - (error of predicted z at t+k·SKIP) / (error of copying z0)`. 1 is perfect, 0 is no better than "nothing changes", and negative is worse.
- **action_sensitivity_k** is how much the prediction moves when actions are shuffled across the batch, relative to the copy-z0 error. Near 0 means the predictor ignores the actions.
- **eff_rank** is the effective number of dimensions used by `z0`, a collapse alarm (maximum 256).

Every `--eval-every` steps (default 1000) these are printed for train and validation windows. After training it prints train / val / test once and writes everything to `<out>.report.json`. 

## Results

All runs use the same episode split (`--split-seed 0`, 10% validation, 10% test), batch size 128, and no `--final`. Skill is measured against each model's own copy-z0 baseline, so it is not directly comparable across encoders; treat it as a rough guide.

| Run | Encoder | Patch | Steps | LR | Inverse dynamics (`--inv-weight` / `--inv-pred-weight`, warmup) |
|---|---|---|---|---|---|
| A | CNN | n/a | 6,000 | 1e-3 | 1.0 / 0.5, 1000 |
| B | ViT | 8 | 6,000 | 3e-4 | off (0 / 0.5, no head so both terms are inactive) |
| C | ViT | 4 | 6,000 | 3e-4 | off (0 / 0.5, no head so both terms are inactive) |
| D | ViT | 4 | 30,000 | 3e-4 | 1.5 / 0.5, 3000 |

Validation (final, 12,795 windows):

| Run | skill +5 | +10 | +15 | +20 | +25 | Eff. rank of z0 |
|---|---|---|---|---|---|---|
| A | 0.941 | 0.953 | 0.941 | 0.925 | 0.910 | 79.7 |
| B | 0.873 | 0.905 | 0.888 | 0.863 | 0.832 | 34.8 |
| C | 0.949 | 0.964 | 0.960 | 0.949 | 0.940 | 43.6 |
| D | 0.946 | 0.954 | 0.945 | 0.929 | 0.914 | 73.9 |

| Run | action sens. +5 | +10 | +15 | +20 | +25 |
|---|---|---|---|---|---|
| A | 0.509 | 0.497 | 0.601 | 0.671 | 0.711 |
| B | 0.554 | 0.573 | 0.611 | 0.656 | 0.688 |
| C | 0.540 | 0.502 | 0.602 | 0.675 | 0.718 |
| D | 0.464 | 0.494 | 0.614 | 0.685 | 0.724 |

Test (final, 12,245 windows; reporting only):

| Run | skill +5 | +10 | +15 | +20 | +25 | Eff. rank of z0 |
|---|---|---|---|---|---|---|
| A | 0.943 | 0.954 | 0.945 | 0.933 | 0.921 | 80.7 |
| B | 0.879 | 0.908 | 0.892 | 0.878 | 0.863 | 34.2 |
| C | 0.947 | 0.963 | 0.960 | 0.954 | 0.949 | 44.7 |
| D | 0.948 | 0.956 | 0.948 | 0.934 | 0.922 | 75.8 |

Test skill tracks validation skill closely (within about 0.01 for every run and horizon), so there is no sign of overfitting to the validation episodes.

### Observations

- **Patch size matters a lot.** Going from 8×8 to 4×4 patches (B to C) raises validation skill at +5 from 0.873 to 0.949 and at +25 from 0.832 to 0.940, at roughly 4× the cost.
- **Local skill did not predict the leaderboard.** Run C has the highest local skill, but run D, the best on the leaderboard, is lower at the longer horizons (0.914 vs 0.940 at +25 on validation). D's effective rank is far higher (about 76 vs 45), meaning it uses many more embedding dimensions. Skill is a ratio to a copy-z0 baseline that depends on the embedding space, so this gap should not be read as C being the better model.
- **D changed three things at once** relative to C (30k steps, inverse dynamics on at weight 1.5, warmup 3000), so these runs do not isolate which one drove the leaderboard gain. An ablation with `--inv-weight 0` at 30k steps would.
- **Training dynamics.** Run C collapsed transiently at step 1000 (effective rank 1.09, negative skill) and recovered by step 2000. In D, validation skill and effective rank plateau after about 25k steps (rank 75.9 at 25k, 76.1 at 30k).
- **Action sensitivity** is between 0.46 and 0.73 in every run, so the predictor is using the actions in all of them, and it grows with the horizon.

## Run it

### Train and export

From this directory, with the official challenge corpus extracted to `corpus/`:

```bash
# ViT encoder, inverse dynamics on (default)
python train_inv.py --corpus corpus --out inv.onnx

# Best leaderboard configuration (run D): longer training, stronger inverse dynamics
python train_inv.py --corpus corpus --steps 30000 --patch 4 --inv-weight 1.5 --inv-warmup 3000 --out inv_vit30k.onnx

# Baseline CNN encoder, for comparison
python train_inv.py --corpus corpus --encoder cnn --out inv_cnn.onnx

# Ablation: real inverse-dynamics part only
python train_inv.py --corpus corpus --inv-pred-weight 0 --out inv_real_only.onnx

# Final run for submission: train on every episode (no holdout, no reports)
python train_inv.py --corpus corpus --final --out final.onnx
```


### Notes

- `--floor` exports the untrained, no-dynamics floor model (the score-0 reference).
- Keep `--split-seed` fixed across runs so validation numbers are comparable.
