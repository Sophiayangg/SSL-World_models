"""The exported ONNX file meets the submission requirements (uses the official checker in challenge/).

Runs on the untrained architecture: size, graph, names, shapes and contract do not depend on the weights. The
trained model is checked the same way by export.py at the end of the training job.
"""

import os

import pytest
import torch

pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from export import MAX_BYTES, OPSET, export_onnx, official_check, parity  # noqa: E402
from world_model import WorldModel  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = WorldModel().eval()
    # nn.TransformerEncoder deep-copies one layer, so at init all 4 layers are identical and the exporter stores
    # them once (8.4 MiB). Trained layers differ; perturb every weight so the file has its trained size.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 1e-3)
    path = export_onnx(model, tmp_path_factory.mktemp("onnx") / "model.onnx")
    return model, path


def test_file_is_under_20_mib(exported):
    model, path = exported
    size = os.path.getsize(path)
    weights = sum(p.numel() for p in model.parameters()) * 4
    assert size >= weights, "weights were deduplicated: the size check would not reflect a trained model"
    assert size <= MAX_BYTES, f"{size / 2**20:.2f} MiB"


def test_opset_and_io_names(exported):
    m = onnx.load(str(exported[1]))
    assert max(i.version for i in m.opset_import if i.domain in ("", "ai.onnx")) >= OPSET
    assert sorted(i.name for i in m.graph.input) == ["actions", "frames"]
    assert len(m.graph.output) == 1


def test_onnx_matches_pytorch(exported):
    diff, scale = parity(*exported)
    assert diff <= 1e-3 * max(1.0, scale), f"max |diff| {diff:.2e} at output scale {scale:.2f}"


def test_official_challenge_checker_passes(exported):
    assert official_check(exported[1])
