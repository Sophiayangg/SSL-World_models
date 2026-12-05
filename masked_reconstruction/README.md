# Method 1: Masked reconstruction (action-conditioned world model)

Leaderboard score — **0.267** (reference model = 1.0).

A CNN autoencoder learns a 64-dimensional embedding by reconstructing hidden pixels in three frames. We then freeze the encoder and train a residual MLP to predict future embeddings from the actions. Both stages use the recorded episodes without labels.

## Folder contents

| **Path** | **What it is** |
| --- | --- |
| `mask25_patch2_model.onnx` | Final export (6.10 MiB), containing the encoder and dynamics predictor |
| `train_masked_autoencoder.py` | Masked reconstruction training and corpus loading |
| `train_dynamics.py` | Dynamics training, validation, checkpoint selection, and ONNX export |
| `evaluate_latent.py` | Held-out latent MSE for the exported ONNX |
| `evaluate_readout.py` | Optional ridge regression probe for dot position |
| `episode_split_80_10_10.json` | Fixed split of 2,665 training, 333 validation, and 334 test episodes |
| `requirements.txt` | Python dependencies |

## How it works

### Data

- **Input window** — Three 64×64 RGB frames at t−10, t−5, and t.
- **Actions** — The next 25 two-dimensional actions, grouped into five blocks of shape `[5, 10]`.
- **Forecast targets** — Five three-frame windows ending at +5, +10, +15, +20, and +25 steps. All windows stay within a single episode.

### Model

| **Part** | **Details** |
| --- | --- |
| Encoder | Stacks three RGB frames and their three binary mask channels. Four stride-2 convolutions use 32, 48, 64, and 96 channels. The final 96×4×4 feature map is flattened and projected to 64 dimensions. |
| Decoder | Maps the embedding back to three RGB frames with a linear projection and four transposed convolutions. Used during reconstruction training. |
| Predictor | At each step, concatenates the current 64-D embedding with a block of 10 action values. A residual MLP predicts an update to the embedding and rolls forward five times. |

The ONNX takes clean frames `[64, 3, 3, 64, 64]` and actions `[64, 5, 10]`. Its output `[64, 6, 64]` contains the current embedding followed by five forecasts.

### Training objectives

1. **Masked reconstruction** — Hide 25% of each frame using random 2×2 patches. Compute squared RGB error on the hidden pixels. Pixels that change by more than 0.08 in any RGB channel between adjacent frames receive weight 10 and other pixels receive weight 1. Divide the weighted error sum by the sum of the weights.
2. **Latent forecasting** — Freeze the encoder. Use embeddings of the actual future windows as targets and train the predictor with MSE averaged over the five forecast horizons.

## Results

### Final losses

| **Metric** | **Validation** | **Test** |
| --- | ---: | ---: |
| Masked reconstruction MSE | 0.000975 | — |
| Dynamics latent MSE | 0.091642 | 0.092753 |

The test result comes from the exported ONNX on 13,810 held-out rollout windows. Test latent MSE was about 1.2% higher than validation latent MSE.

| **Forecast horizon** | **+5** | **+10** | **+15** | **+20** | **+25** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test latent MSE | 0.05961 | 0.08687 | 0.10023 | 0.10674 | 0.11031 |

### Effect of Patch Size and Loss Weighting on Forecasting

The validation table shows the percentage reduction in latent MSE versus repeating the starting embedding. Each run uses its own encoder and persistence baseline.

| Random mask · loss | +5 | +10 | +15 | +20 | +25 |
|---|---:|---:|---:|---:|---:|
| 8×8 · 10× motion | 38% | 57% | 64% | 66% | 67% |
| 8×8 · 50/50 moving/static | 2% | 16% | 25% | 28% | 27% |
| 2×2 · 10× motion | 40% | 59% | 63% | 64% | 64% |

With the **50/50 loss** (`--balanced-motion-loss`), we compute masked reconstruction MSE separately for moving and static pixels, then average the two group errors. If a batch has no scored pixels from one group, the other group supplies the full loss. With 8×8 masks, 10× motion weighting gave larger gains over each run’s own latent persistence baseline at all five horizons. We kept 10× weighting fixed for the patch-size comparison.

The 2×2 run scored slightly higher than 8×8 on the challenge leaderboard, although both scores remained low.

`evaluate_readout.py` also provides an exploratory dot-position probe. The final comparison used validation latent MSE relative to persistence and the official leaderboard score.

## Run it

### Train and export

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

Check the export with the official challenge repository’s `test_submission.py`.

### Evaluate the exported model

From this directory, run:

```bash
python evaluate_latent.py train.zip mask25_patch2_model.onnx \
  --split episode_split_80_10_10.json \
  --eval-split test
```

The script prints the MSE for each horizon and the mean `test latent MSE`. Adjust the corpus and model paths if the files are stored elsewhere.

