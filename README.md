# SSL World Models

> [!NOTE]
> ### Inverse dynamics is our best-performing model
>
> It earned our highest challenge leaderboard score of **1.10691**.
> 
> Use the [inverse dynamics trained ONNX model](inverse_dynamics/inv_vit30k.onnx) that can also be found in [`inverse_dynamics/`](inverse_dynamics/).
---

**Which training objective learns representations that best predict what happens after an action sequence?**

Our team compares four self-supervised learning (SSL) objectives on the [World Models Challenge](https://github.com/galilai-group/stable-challenge-world-models). Each of us trained a world model with a different objective, using the same data, split, and evaluation. Every model gets three 64×64 RGB frames (t−10, t−5, t) and the next 25 actions. It outputs the current embedding z₀ and five predicted future embeddings ẑ₁ … ẑ₅, one every 5 steps.

## Methods

| # | Method | Idea | Folder |
|---|---|---|---|
| 1 | Masked reconstruction | hide image patches, rebuild them | [`masked_reconstruction/`](masked_reconstruction/) |
| 2 | Denoising reconstruction with keypoints | add noise, rebuild clean frames and an agent dot map | [`denoising_keypoints/`](denoising_keypoints/) |
| 3 | JEPA | predict embeddings of hidden parts, not pixels | [`jepa/`](action_conditioned_jepa(world_model)/) 
| 4 | Inverse dynamics | predict the action from two frames | [`inverse_dynamics/`](inverse_dynamics/) |

Each folder is self-contained and has its own README covering the method, how to train it, the best model, and the results.

## Shared setup

- **Data:** the official challenge corpus only (3,332 episodes, 2-D actions, no state labels or rewards). The corpus is **not** stored in this repo; download it from the challenge.
- **Split:** 80 / 10 / 10 by episode, so validation and test videos are never seen in training.
- **Reported:** final train / validation / test losses and the leaderboard score (reference model = 1.0).
- **Planned:** a linear probe on frozen embeddings, to compare the four representations directly.

## Results

| Method | Leaderboard | Val loss | Test loss |
|---|---|---|---|
| Masked reconstruction |	**0.267** |0.092| 0.093|
| Denoising + keypoints | **0.952** | 0.469 | 0.482 |
| JEPA | **1.038** | 8.958 | 9.064 |
| Inverse dynamics | **1.10691** | 0.946 | 0.948 |

Each loss is that method's own training objective, so compare them within a method (train vs. val vs. test), not across methods. The leaderboard score is the comparison across methods.

## Team

Charu · Sophia · Delyce · Selina
