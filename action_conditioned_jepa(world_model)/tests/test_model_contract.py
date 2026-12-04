"""The PyTorch model obeys the challenge contract, fits the size cap, and the objective targets the v1 failure."""

import pytest
import torch

from jepa import JEPA
from world_model import WorldModel

B, MAX_MIB = 64, 20


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return WorldModel().eval()


@pytest.fixture(scope="module")
def inputs():
    g = torch.Generator().manual_seed(0)
    return torch.rand(B, 3, 3, 64, 64, generator=g), torch.rand(B, 5, 10, generator=g) * 2 - 1


@pytest.fixture(scope="module")
def z(model, inputs):
    with torch.no_grad():
        return model(*inputs)


def other_actions(seed=1):
    return torch.rand(B, 5, 10, generator=torch.Generator().manual_seed(seed)) * 2 - 1


def test_output_shape_and_finite(z):
    assert z.shape[:2] == (B, 6) and 1 <= z.shape[2] <= 1024
    assert torch.isfinite(z).all()


@torch.no_grad()
def test_z0_does_not_depend_on_actions(model, inputs, z):
    z2 = model(inputs[0], other_actions())
    torch.testing.assert_close(z2[:, 0], z[:, 0])


@torch.no_grad()
def test_rollout_is_causal(model, inputs, z):
    frames, actions = inputs
    for k in range(1, 5):
        changed = actions.clone()
        changed[:, k:] = other_actions(k)[:, k:]
        torch.testing.assert_close(model(frames, changed)[:, :k + 1], z[:, :k + 1])


@torch.no_grad()
def test_samples_are_independent_and_deterministic(model, inputs, z):
    perm = torch.randperm(B, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(model(inputs[0][perm], inputs[1][perm]), z[perm], atol=1e-5, rtol=1e-4)
    assert torch.equal(model(*inputs), z)


@torch.no_grad()
def test_predictions_depend_on_actions(model, inputs, z):
    assert not torch.allclose(model(inputs[0], other_actions())[:, 1:], z[:, 1:])


def test_parameters_fit_the_size_cap(model):
    mib = sum(p.numel() for p in model.parameters()) * 4 / 2**20
    assert mib < MAX_MIB - 1, f"{mib:.1f} MiB of float32 weights leaves no room for the ONNX graph"


def test_objective_is_finite_and_trains_every_module():
    torch.manual_seed(0)
    jepa = JEPA()
    clip = torch.rand(8, 8, 3, 64, 64)
    loss, metrics, out = jepa(clip, torch.rand(8, 5, 10) * 2 - 1)
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in metrics.values())
    assert out["Z"].shape == (8, 6, 256) and out["pred"].shape == (8, 5, 256)
    loss.backward()
    wm = jepa.world_model
    for name, p in [("encoder", wm.encoder.patch_embed.weight), ("readout", wm.encoder.proj.weight),
                    ("action encoder", wm.action_encoder.encoder[0].weight),
                    ("predictor", wm.predictor.network[0].weight)]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name


def test_temporal_vcreg_penalizes_time_invariant_embeddings():
    """The v1 1-bit solution varies across clips but not within them. The global VCReg alone barely penalizes
    that; the temporal term (deviation from the clip mean) gives it the maximum variance penalty."""
    jepa = JEPA()
    g = torch.Generator().manual_seed(0)
    static = torch.randn(256, 1, 256, generator=g).expand(256, 6, 256)
    moving = torch.randn(256, 6, 256, generator=g)
    deviation = lambda Z: (Z - Z.mean(1, keepdim=True)).flatten(0, 1)
    _, var_global_static, _ = jepa.vcreg(static.flatten(0, 1))
    _, var_t_static, _ = jepa.vcreg(deviation(static))
    _, var_t_moving, _ = jepa.vcreg(deviation(moving))
    assert var_global_static < 0.05      # global term: looks healthy
    assert var_t_static > 0.49           # temporal term: maximal penalty (hinge is halved, max 0.5)
    assert var_t_moving < 0.1


def test_ema_option_keeps_online_targets_out_of_the_graph():
    torch.manual_seed(0)
    jepa = JEPA(use_ema=True)
    assert all(not p.requires_grad for p in jepa.target_encoder.parameters())
    loss, _, _ = jepa(torch.rand(4, 8, 3, 64, 64), torch.rand(4, 5, 10))
    loss.backward()
    before = [p.clone() for p in jepa.target_encoder.parameters()]
    with torch.no_grad():
        for p in jepa.world_model.encoder.parameters():
            p.add_(1.0)
    jepa.update_target_encoder(0.5)
    assert any(not torch.equal(a, b) for a, b in zip(before, jepa.target_encoder.parameters()))
