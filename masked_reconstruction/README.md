# Method 1: Masked reconstruction

Leaderboard score: 0.267 (reference model = 1.0).

Pretrain a CNN autoencoder to reconstruct hidden RGB pixels from three frames sampled five steps apart. Each frame includes a binary mask channel. The final model uses random 2×2 patches, masks 25% of each frame, and gives 10× weight to pixels that change by more than 0.08 in any RGB channel between adjacent frames in the window.

Freeze the 64-dimensional encoder and train an action-conditioned residual MLP with latent MSE. Each rollout step takes five 2-D actions and predicts the change in the embedding. Five rollout steps predict the embeddings at +5, +10, +15, +20, and +25. The ONNX export uses clean input frames.

## Reproduce the final run

From this directory, download the official challenge corpus as `train.zip` and run:

```bash
python -m pip install -r requirements.txt

python train_masked_autoencoder.py train.zip \
  --split episode_split_80_10_10.json \
  --mask-ratio 0.25 --patch-size 2 --motion-weight 10 \
  --output mask25_patch2_autoencoder.pt

python train_dynamics.py train.zip \
  --split episode_split_80_10_10.json \
  --encoder mask25_patch2_autoencoder.pt \
  --out mask25_patch2_model.onnx
```

The included split uses 2,665 training, 333 validation, and 334 test episodes. Use the challenge repository’s `test_submission.py` to check the exported ONNX file before uploading. Pass `--test` to the dynamics script to score the selected checkpoint on the local test split.

## Validation results

The final 2×2 run reached a best masked reconstruction MSE of **0.000975** and a best mean latent forecast MSE of **0.091642**. The table shows the percentage reduction in latent MSE versus repeating the starting embedding. Each run uses its own encoder and persistence baseline.

| Random mask · loss | +5 | +10 | +15 | +20 | +25 |
|---|---:|---:|---:|---:|---:|
| 8×8 · 10× motion | 38% | 57% | 64% | 66% | 67% |
| 8×8 · 50/50 moving/static | 2% | 16% | 25% | 28% | 27% |
| 2×2 · 10× motion | 40% | 59% | 63% | 64% | 64% |

With the **50/50 loss** (`--balanced-motion-loss`), we compute masked reconstruction MSE separately for moving and static pixels, then average the two group errors. If a batch has no scored pixels from one group, the other group supplies the full loss. With 8×8 masks, 10× motion weighting gave larger gains over each run’s own latent persistence baseline at all five horizons. We kept 10× weighting fixed for the patch-size comparison.

The 2×2 run scored slightly higher than 8×8 on the challenge leaderboard, although both scores remained low.

## Held-out test evaluation

From this folder, run the saved ONNX model on the held-out test episodes using the original 80/10/10 split. No retraining is needed.

```bash
python evaluate_latent.py train.zip mask25_patch2_model.onnx \
  --split episode_split_80_10_10.json \
  --eval-split test
```

If `train.zip` is stored elsewhere, replace it with its path.

The final 2×2 masking model achieved a **test latent MSE of 0.09275** across **13,810 rollout windows**, compared with **0.09164** on validation. The test loss averages the squared error between predicted and observed embeddings at +5, +10, +15, +20, and +25 steps.

## Optional linear probe

`evaluate_readout.py` fits a ridge regression from frozen embeddings to the dot’s `(x, y)` position estimated from the frames. The probe was exploratory. The final comparison above used validation latent MSE relative to persistence and the official leaderboard score.
