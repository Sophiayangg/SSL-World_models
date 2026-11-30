# SSL World Models

**Which training objective learns representations that best predict what happens after an action sequence?**

A team project comparing four self-supervised learning (SSL) objectives on the [World Models Challenge](https://github.com/galilai-group/stable-challenge-world-models). Every model gets three 64×64 RGB frames (t−10, t−5, t) and the next 25 actions. It outputs the current embedding z₀ and five predicted future embeddings ẑ₁ … ẑ₅, one every 5 steps.

The hard part: the agent is a small moving dot, about 12 pixels of a 64×64 frame, and it moves a median of 5 pixels over five steps. A model can easily ignore it.

## Methods

| # | Method | Idea | Owner | Folder |
|---|---|---|---|---|
| 1 | Masked reconstruction | hide image patches, rebuild them | _name_ | `masked_reconstruction/` |
| 2 | Denoising reconstruction with keypoints | add noise, rebuild clean frames and an agent dot map | Sophia Yang | [`denoising_keypoints/`](denoising_keypoints/) |
| 3 | JEPA | predict embeddings of hidden parts, not pixels | _name_ | `jepa/` |
| 4 | Inverse dynamics | predict the action from two frames | _name_ | `inverse_dynamics/` |

Each folder is self-contained and has its own README covering the method, how to train it, the best model, and the results.

## Shared setup

- **Data:** the official challenge corpus only (3,332 episodes, 2-D actions, no state labels or rewards). The corpus is **not** stored in this repo; download it from the challenge.
- **Split:** 80 / 10 / 10 by episode, so validation and test videos are never seen in training.
- **Reported:** final train / validation / test losses and the leaderboard score (reference model = 1.0).
- **Planned:** a linear probe on frozen embeddings, to compare the four representations directly.

## Results

| Method | Leaderboard | Val loss | Test loss |
|---|---|---|---|
| Masked reconstruction | | | |
| Denoising + keypoints | **0.952** | 0.469 | 0.482 |
| JEPA | | | |
| Inverse dynamics | | | |

Each loss is that method's own training objective, so compare them within a method (train vs. val vs. test), not across methods. The leaderboard score is the comparison across methods.

## Adding your method

1. Make a folder named after your method.
2. Put in only what is needed to train and run your best model: code, the exported `.onnx`, its config, and its results.
3. Add a `README.md` in your folder, and fill in your row in both tables above.
4. Don't commit the corpus, virtual environments, or large checkpoints. GitHub rejects files over 100 MB.
