# Method 2: Denoising Reconstruction with Keypoints

Leaderboard score: **0.952** (reference model = 1.0).

The encoder learns **only from reconstruction**. It rebuilds clean frames, and a "dot map" of the agent, from noisy input. The predictor learns to roll the embedding forward with the actions. No labels are used anywhere.

## Folder contents

| Path | What it is |
|---|---|
| `model/model_0952.onnx` | **the best model** (leaderboard 0.952): encoder + predictor |
| `model/submission_validation.txt` | output of the official submission checker on it (all checks passed) |
| `model/stage1_config.json`, `model/stage1_history.json` | settings, episode split and training log of its stage 1 (scored 0.947 on its own) |
| `results/` | the 80 / 10 / 10 study: final train/val/test losses and curves for stages 1 and 2 |
| `world_model.py` | the whole model: encoder with keypoints, predictor, image + dot-map decoders |
| `train.py` | training: dot maps, losses, train/val/test evaluation, ONNX export + official check |
| `data.py` | corpus loading and episode-safe frame/action windows |
| `proxy_eval.py` | local stand-in for the leaderboard tasks |
| `plot_history.py` | training-curve plot |
| `oscar/` | setup and Slurm scripts for Brown's Oscar GPUs |

## How it works

### Finding the agent without labels
- **Dot map.** For each episode, the per-pixel median over time is the empty background: the moving agent gets voted out. Pixels whose largest RGB difference from the background is above 0.12 are the agent. The mask is pooled to 32×32.
- **4 keypoints.** The encoder outputs 4 spatial-softmax points per frame. A small decoder draws Gaussians at those points and must reproduce the dot map, so one point learns to track the agent. Their (x, y) over 3 frames, 24 numbers, go directly into z.
- **Agent-weighted, denoising loss.** Agent pixels count ×51 in the image loss. Gaussian noise (σ = 0.05) is added to the input, and the targets are clean.

### Model

| Part | Details |
|---|---|
| Encoder | CNN (232-D) + keypoint branch (24-D) → z, 256-D |
| Predictor | residual MLP, 512 hidden units: ẑₖ₊₁ = ẑₖ + MLP([ẑₖ, aₖ]), 5 steps × 5 actions |
| Image decoder | z → frames (training only) |
| Dot-map decoder | keypoints of z → 32×32 dot map (training only) |

The submitted ONNX model is **encoder + predictor**: frames `[B,3,3,64,64]` (RGB in [0,1]) + actions `[B,5,10]` → z `[B,6,256]`. `z[:,0]` doesn't depend on the actions, and `z[:,k]` uses only the first k action groups.

### Training: three paths, one loss
1. **Rebuild the present** (trains encoder + decoders): `rec_now`, a weighted MSE, and `fg_now`, the dot-map BCE.
2. **Imagine the future** (trains encoder + predictor + decoders): each ẑₖ is decoded and compared with the real future frame and dot map, giving `rec_pred` and `fg_pred`.
3. **Match the real future** (trains the predictor only, with stop-gradient targets): `lat`, a variance-scaled latent MSE, and `nce`, an InfoNCE loss where each prediction must pick its own future out of the 128 in the batch.

```
L = rec_now + rec_pred + 0.1·(fg_now + fg_pred) + lat + 0.2·nce
```

### Hyperparameters
AdamW, weight decay 1e-4, 300-step warmup + cosine decay, gradient clip 1.0, batch 128. Stage 1: 30k steps at lr 1e-3. Stage 2: 30k more steps from the stage-1 checkpoint at lr 3e-4. NCE temperature 0.1, dot-map positive weight 30, keypoint coordinates scaled ×4 inside z.

## Results

**Leaderboard model** (`model/`):

| Stage | Training | Leaderboard |
|---|---|---|
| 1 | 30k steps, lr 1e-3, 90 % of videos (10 % held out for validation) | 0.947 |
| 2 | 30k more steps from stage 1, lr 3e-4, **all** videos | **0.952** |

**80 / 10 / 10 study** (`results/`): the same two-stage recipe, with 10 % of videos held out for validation and 10 % for test in both stages, to measure generalization. These are the final losses after stage 2:

| Final loss | Train | Val | Test |
|---|---|---|---|
| total | 0.420 | 0.469 | 0.482 |
| rec_now | 0.00029 | 0.00040 | 0.00039 |
| rec_pred | 0.00182 | 0.00510 | 0.00516 |
| lat | 0.082 | 0.113 | 0.117 |
| plan acc. (1 true vs 7 fake action sequences, chance 12.5%) | 68% | 48% | 53% |

Validation ≈ test on every loss. The current frame is rebuilt almost equally well on unseen videos; long-range future prediction is the harder part.

![training curves](results/curves.png)

## Run it

The code needs the official challenge repo (for its corpus loader and submission checker) in a folder called `official/`, at the commit in `official_revision.txt`, plus the corpus in `corpus/`:

```bash
git clone https://github.com/galilai-group/stable-challenge-world-models.git official
git -C official checkout $(cat official_revision.txt)
mkdir -p corpus && unzip train.zip -d corpus        # the challenge corpus, not stored here
pip install -r requirements.txt
```

Train the leaderboard model:
```bash
# stage 1: 90 % train / 10 % validation
python train.py --corpus corpus --out runs/stage1 --device cuda --steps 30000 --batch-size 128 --eval-every 1000
# stage 2: continue on all videos (no validation set, so the final validation scoring is skipped)
python train.py --corpus corpus --out runs/stage2_all --device cuda --steps 30000 --batch-size 128 --eval-every 1000 \
    --init-from runs/stage1/checkpoint.pt --lr 3e-4 --val-fraction 0
```

The 80 / 10 / 10 study:
```bash
python train.py --corpus corpus --out runs/split80 --device cuda --steps 30000 --batch-size 128 \
    --eval-every 1000 --val-fraction 0.1 --test-fraction 0.1
python train.py --corpus corpus --out runs/split80_cont --device cuda --steps 30000 --batch-size 128 \
    --eval-every 1000 --val-fraction 0.1 --test-fraction 0.1 --init-from runs/split80/checkpoint.pt --lr 3e-4
python plot_history.py curves.png runs/split80/history.json runs/split80_cont/history.json
```

Training writes `model.onnx` (encoder + predictor), `checkpoint.pt` (all weights, including decoders), and `final_losses.json`, and runs the official submission checker. To score an ONNX on the local proxy tasks:
```bash
python proxy_eval.py runs/stage1/model.onnx --split-from runs/stage1/config.json
```

On Oscar: run `bash oscar/setup.sh` once, then `sbatch oscar/train_gpu.sbatch`.
