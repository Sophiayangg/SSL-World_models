import numpy as np

data = np.load("../train.npz")
offsets = data["offsets"]

num_episodes = len(offsets) - 1

# Shuffle episode IDs reproducibly
rng = np.random.default_rng(42)
episodes = rng.permutation(num_episodes)

# Split: 80% train, 10% validation, 10% test
train_end = int(num_episodes * 0.8)
val_end = int(num_episodes * 0.9)

train = episodes[:train_end]
val = episodes[train_end:val_end]
test = episodes[val_end:]

# Save episode IDs
np.savez(
    "splits.npz",
    train=train,
    val=val,
    test=test
)

print("Total episodes:", num_episodes)
print("Training episodes:", len(train))
print("Validation episodes:", len(val))
print("Testing episodes:", len(test))
print("Saved splits.npz")