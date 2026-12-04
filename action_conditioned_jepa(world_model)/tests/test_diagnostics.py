"""Unit tests of the diagnostic metrics on synthetic worlds where the right answer is known (no data, no model)."""

import math

import pytest
import torch

from diagnostics import check, spectrum, summarize

N, K, D = 512, 6, 64


def toy_world(seed=0):
    """A scene bit plus a 2-D agent position moved by the actions, embedded with random Fourier features.

    Returns Z [N, 6, D] (embeddings of the real observations), the embeddings a perfect world model predicts with the
    true actions, and the ones it predicts with another clip's actions.
    """
    g = torch.Generator().manual_seed(seed)
    scene = torch.randint(0, 2, (N, 1, 1), generator=g).float()
    pos0 = torch.rand(N, 1, 2, generator=g)
    actions = (torch.rand(N, K - 1, 2, generator=g) - 0.5) * 0.3
    W = torch.randn(3, D, generator=g) * 3
    b = torch.rand(D, generator=g) * 2 * math.pi

    def embed(pos):
        x = torch.cat([scene.expand(-1, pos.shape[1], 1), pos], -1)
        return torch.cos(x @ W + b)

    pos = torch.cat([pos0, pos0 + actions.cumsum(1)], 1)
    other = actions[torch.randperm(N, generator=g)]
    shuffled_pos = pos0 + other.cumsum(1)
    return embed(pos), embed(pos[:, 1:]), embed(shuffled_pos)


def failing(metrics):
    return {msg.split(" ")[0] for msg in check(metrics)}


def test_spectrum_of_isotropic_gaussian_is_full_rank():
    z = torch.randn(8192, 16, generator=torch.Generator().manual_seed(0))
    rank, top = spectrum(z)
    assert rank > 15 and top < 0.1


def test_healthy_world_model_passes_every_gate():
    Z, pred, shuffled = toy_world()
    noise = torch.randn(pred.shape, generator=torch.Generator().manual_seed(1)) * 0.01
    m = summarize(Z, pred + noise, shuffled + noise)
    assert check(m) == [], check(m)


def test_one_bit_scene_embedding_is_flagged_as_collapsed():
    """The v1 failure: every clip maps to one of two points (which scene), constant over time."""
    g = torch.Generator().manual_seed(0)
    scene = torch.randint(0, 2, (N, 1, 1), generator=g).float()
    direction = torch.randn(1, 1, D, generator=g)
    Z = (scene * direction + 5.0).expand(N, K, D).clone()
    pred = Z[:, 1:] + torch.randn(N, K - 1, D, generator=g) * 0.01  # predictor jitter, as v1 had
    m = summarize(Z, pred, pred.clone())
    assert m["effective_rank"] < 1.01 and m["top_eig_share"] > 0.99
    assert m["within_clip_share"] < 1e-9
    assert m["pred_to_copy"] == float("inf")  # the targets never move, so copy-z0 is perfect
    assert {"effective_rank", "top_eig_share", "within_clip_share", "pred_to_copy",
            "pred_to_shuffled", "temporal_retrieval"} <= failing(m)


def test_no_dynamics_model_does_not_beat_copy_z0():
    Z, _, _ = toy_world()
    copy = Z[:, :1].expand(N, K - 1, D)
    m = summarize(Z, copy, copy)
    assert m["pred_to_copy"] == pytest.approx(1.0)
    assert "pred_to_copy" in failing(m)


def test_action_blind_predictor_fails_action_sensitivity():
    """A predictor that ignores the actions scores the same with any clip's actions."""
    Z, _, _ = toy_world()
    blind = Z[:, :1] + (Z[:, 1:] - Z[:, :1]).mean(0, keepdim=True)  # average motion, whatever the actions
    m = summarize(Z, blind, blind)
    assert m["pred_to_shuffled"] == pytest.approx(1.0)
    assert "pred_to_shuffled" in failing(m)


def test_constant_embedding_gives_inf_not_nan():
    Z = torch.zeros(N, K, D)
    m = summarize(Z, Z[:, 1:], Z[:, 1:])
    assert m["pred_to_copy"] == float("inf") and m["pred_to_shuffled"] == float("inf")
    assert not any(isinstance(v, float) and math.isnan(v) for v in m.values())
    assert "effective_rank" in failing(m)
