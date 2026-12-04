# Method 3: JEPA (action-conditioned joint-embedding prediction)

Leaderboard score: **1.038** (reference model = 1.0).

The model never reconstructs pixels. An encoder turns the frames into an embedding, a predictor rolls that embedding
forward with the actions, and the training signal compares the predicted embeddings with the encoder's embeddings of
the real future frames. Variance–covariance regularization and InfoNCE keep the embeddings from collapsing. No labels
are used anywhere.

## Folder contents

| Path | What it is |
|---|---|
| `model/model.onnx` | **the best model** (leaderboard 1.038): encoder + action encoder + predictor |
| `model/submission_validation.txt` | export check, output of the official submission checker (all passed) and the test-split quality gates |
| `model/config.json` | settings of the submitted run (Slurm job 9319638, step 30,000) |
| `model/history.jsonl` | training log: losses every 100 steps, losses and diagnostics on validation every 1,000 steps |
| `model/final_losses.json` | final train / validation / test losses and diagnostics of the submitted checkpoint |
| `model/diagnostics_test.json` | diagnostics of `model.onnx` on 2,048 test clips |
| `encoder.py`, `action_encoder.py`, `predictor.py`, `world_model.py` | the model |
| `jepa.py` | the training objective |
| `dataset.py` | memory-mapped corpus, 8-frame clips with 25 actions, episode-balanced sampling |
| `split_data.py`, `splits.npz` | the 80 / 10 / 10 episode split (seed 42): 2,665 / 333 / 334 episodes |
| `train.py` | training, validation, checkpointing |
| `export.py` | ONNX export, PyTorch-vs-ONNX check, official submission checker |
| `diagnostics.py` | collapse and dynamics diagnostics with pass/fail quality gates |
| `final_losses.py` | computes `model/final_losses.json` |
| `challenge/` | unmodified copies of the official loader and checker (commit `b6f3843`, see `challenge/SOURCE.md`) |
| `tests/` | 24 tests: model contract, ONNX export, diagnostics, trained-model gates |
| `train.slurm` | Oscar job: train → export → checker → test diagnostics |

## How it works

### Data
- **Corpus:** `train.npz` from the challenge, with 3,332 episodes in two fixed scenes. The maze has 1,700 episodes of 100 steps; the two-room has 1,632 of 50 steps.
- **Loading:** the file is memory-mapped, so it is never loaded into RAM.
- **One training item:** 8 frames 5 steps apart, o[t−10] … o[t+25], plus the 25 actions a[t] … a[t+24], reshaped to `[5, 10]`.
- **Windows:** the input window is (o[t−10], o[t−5], o[t]). Target window k ends at o[t+5k], for k = 1…5.
- **Sampling:** episode-balanced, so every episode is equally likely. Maze episodes are twice as long, so uniform sampling would give 82% maze clips.

### Model (4,547,488 parameters)

| Part | Details |
|---|---|
| Encoder (3.86 M) | ViT: 3 RGB frames stacked to 9 channels (−0.5); 8×8 patch embedding → 64 tokens × 256; learned positional embedding; 4 pre-LayerNorm blocks, 8 heads, MLP 1024, GELU, no dropout; LayerNorm; **spatial readout**: Linear 256→32 per token, flatten (2,048), Linear → z, 256-D |
| Action encoder (34 k) | MLP 10 → 128 → 256 (GELU), applied to each 5-step action group separately |
| Predictor (657 k) | residual MLP: ẑₖ = ẑₖ₋₁ + MLP([ẑₖ₋₁, eₖ]), 512 → 512 → 512 → 256 (GELU), 5 steps |

The model maps frames `[B,3,3,64,64]` (RGB in [0,1]) and actions `[B,5,10]` to z `[B,6,256]`:
- `z[:,0]` is the encoder's embedding and does not depend on the actions;
- `z[:,k]` is rolled out from `z[:,k-1]` with action group k only, so it is causal.

The spatial readout replaces mean-pooling. The agent is a 2–3 px dot inside one patch, and averaging the tokens would lose its position.

### Training objective

All 6 windows of a clip (the current one and 5 future ones) go through the encoder in one pass, giving the embeddings Z. The predictor rolls out from Z[:,0]. The targets are Z[:,1:] from the same encoder, with gradients flowing (no stop-gradient, no EMA).

```
L = 25·MSE(ẑ, z) + VCReg(Z) + VCReg(Z − clip mean) + InfoNCE
VCReg(x) = 25·variance + 1·covariance
```

- **Prediction (MSE, ×25):** each ẑₖ should match zₖ.
- **VCReg on all 6 × 128 embeddings:**
  - variance: a hinge on each dimension's standard deviation, so it stays ≥ 1;
  - covariance: the squared off-diagonal covariances, so dimensions don't duplicate each other.
- **Temporal VCReg:** the same regularizer on each embedding minus its clip's mean. That deviation is exactly what changes over 25 steps, the agent. Scene identity is constant within a clip, so this term cannot be satisfied by encoding the scene.
- **InfoNCE (×1, temperature 0.1):** at each step k, ẑₖ must pick its own zₖ among the 128 clips of the batch.

**Why the extra terms.** A first version had the same encoder but mean-pooled the tokens. It used VCReg on z₀ only, an EMA target encoder, prediction weight 1, and selected the checkpoint by validation loss. It collapsed to a one-bit embedding that only said "maze or two-room":
- its losses got stuck at variance 0.715, covariance 1.80 and InfoNCE 3.70;
- its prediction MSE was 0.004, trivially low because nothing changed within a clip.

The spatial readout, VCReg on all windows, temporal VCReg and online targets fixed it.

### Hyperparameters

| Setting | Value |
|---|---|
| Steps / batch | 30,000 steps, batch 128 clips |
| Optimizer | AdamW, lr 5e-4, weight decay 0.01 (not on biases, norms or the positional embedding) |
| Schedule | 1,000-step warmup, then cosine decay to 1% of the peak |
| Gradient clipping | 1.0 |
| Precision | bf16 autocast, losses in float32 |
| Validation | every 1,000 steps on 2,048 fixed, episode-balanced validation clips, with the quality gates |
| Checkpoint | the lowest validation InfoNCE, which was the last step |
| Safety stop | training aborts if, from step 6,000 on, the within-clip share is still below 0.01 |
| Run | 27 minutes on one RTX 3090 |

## Results

### Final losses

`model/final_losses.json` comes from `final_losses.py` on the submitted checkpoint. Each split uses 2,048 episode-balanced clips (seed 0) in batches of 128, in float32.

| Final loss | Train | Val | Test |
|---|---|---|---|
| **total** | 6.847 | 8.958 | 9.064 |
| prediction (MSE) | 0.0265 | 0.0819 | 0.0740 |
| variance | 0.0065 | 0.0274 | 0.0355 |
| covariance | 2.499 | 2.119 | 2.052 |
| temporal variance | 0.0582 | 0.0852 | 0.0955 |
| temporal covariance | 1.766 | 1.491 | 1.387 |
| InfoNCE | 0.303 | 0.487 | 0.501 |

Validation ≈ test on every term. The prediction error on unseen episodes is about 3× the training error, so the dynamics overfit somewhat. The variance and covariance terms depend on the batch, so compare splits with each other, not with other methods.

### Representation and dynamics

These are the same 2,048-clip subsets. The quality gates in `diagnostics.py` are listed in brackets.

| Metric | Train | Val | Test |
|---|---|---|---|
| effective rank (of 256) [≥ 4] | 98.0 | 89.9 | 90.9 |
| within-clip share of variance [≥ 0.05] | 0.763 | 0.764 | 0.748 |
| error ÷ copying z₀ [≤ 0.8] | 0.013 | 0.048 | 0.044 |
| error ÷ shuffled actions [≤ 0.8] | 0.018 | 0.064 | 0.059 |
| temporal retrieval, chance 0.167 [≥ 0.3] | 0.969 | 0.939 | 0.935 |
| batch retrieval among 64, chance 0.016 | 0.970 | 0.927 | 0.920 |

What each metric means:
- **effective rank:** how many independent directions the embedding uses, not one scene bit;
- **within-clip share:** the fraction of the embedding that changes as the agent moves;
- **error ÷ copying z₀:** the model against "nothing moves";
- **error ÷ shuffled actions:** the same model given another clip's actions;
- **temporal retrieval:** whether ẑₖ is closest to the right one of the clip's 6 real embeddings.

All gates pass on the test split. The table below is per prediction step on the test split, from `model/diagnostics_test.json`; MSE is per dimension.

| Step k (×5 environment steps) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| model | 0.033 | 0.055 | 0.076 | 0.095 | 0.111 |
| shuffled actions | 0.674 | 1.187 | 1.387 | 1.452 | 1.471 |
| copy z₀ | 1.390 | 1.832 | 1.737 | 1.750 | 1.758 |

## Run it

Download the challenge corpus and unzip it. `train.zip` contains `train.npz`, which must stay uncompressed for memory-mapping.

```bash
pip install -r requirements.txt
unzip train.zip            # -> train.npz (3.1 GB); pass its path with --data
```

`splits.npz` is included. To regenerate it, run `python split_data.py`, which reads `../train.npz`.

Train, export and check:

```bash
python train.py --data /path/to/train.npz --out-dir runs/my_run
python export.py --ckpt runs/my_run/best.pth --out runs/my_run/model.onnx
python diagnostics.py --model runs/my_run/model.onnx --data /path/to/train.npz --split test --n 2048
python final_losses.py --ckpt runs/my_run/best.pth --data /path/to/train.npz --out runs/my_run/final_losses.json
```

What each step does:
- **`train.py`** writes `best.pth` (lowest validation InfoNCE), `last.pth` and `history.jsonl`. It prints the quality gates at every validation.
- **`export.py`** writes the ONNX file (opset 17) and checks it:
  - the 20 MiB size cap;
  - that the ONNX output matches PyTorch;
  - the official `challenge/test_submission.py`: shapes, determinism, per-sample independence, `z[:,0]` not depending on the actions, and causality.
- **`diagnostics.py`** exits with status 1 if any quality gate fails.

Tests:

```bash
pytest                                                    # contract, export, diagnostics
JEPA_MODEL=model/model.onnx pytest tests/test_trained_model.py   # quality gates on the submitted model
```

**On Oscar:** run `sbatch train.slurm` from this folder. It trains, exports, runs the checker and scores the test split. The script activates `../.venv` and copies `../train.npz` to the node's local disk, so adjust those two paths to your setup.
