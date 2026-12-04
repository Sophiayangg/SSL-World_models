"""Export a trained world model to the challenge's ONNX format and validate it.

    python export.py --ckpt runs/<job>/best.pth --out runs/<job>/model.onnx

Checks (exit status 1 if any fails):
  * file size <= 20 MiB (the upload cap)
  * the ONNX output matches the PyTorch model on random inputs
  * the official challenge checker (challenge/test_submission.py, which uses the evaluator's own loading code):
    input names/shapes, finite [64, 6, D] output with D <= 1024, opset >= 17, determinism, per-sample
    independence, z[:, 0] independent of the actions, causality, and an estimate of evaluation time.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPSET = 17
MAX_BYTES = 20 * 2**20
BATCH, HIST, HORIZON, SIZE, ACTION_WIDTH = 64, 3, 5, 64, 10


def export_onnx(model, out):
    """Export in eval mode with the contract's static shapes."""
    model = model.eval().to("cpu")
    if hasattr(torch.backends, "mha"):
        # keep nn.TransformerEncoderLayer on its plain (exportable) path, not the fused inference kernel
        torch.backends.mha.set_fastpath_enabled(False)
    frames = torch.rand(BATCH, HIST, 3, SIZE, SIZE)
    actions = torch.randn(BATCH, HORIZON, ACTION_WIDTH)
    torch.onnx.export(model, (frames, actions), str(out), input_names=["frames", "actions"], output_names=["z"],
                      opset_version=OPSET, dynamo=False)
    return Path(out)


@torch.no_grad()
def parity(model, path, seed=0):
    """Max |ONNX - PyTorch| on random contract-shaped inputs."""
    import onnxruntime as ort
    g = torch.Generator().manual_seed(seed)
    frames = torch.rand(BATCH, HIST, 3, SIZE, SIZE, generator=g)
    actions = torch.rand(BATCH, HORIZON, ACTION_WIDTH, generator=g) * 2 - 1
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    onnx_z = sess.run(None, {"frames": frames.numpy(), "actions": actions.numpy()})[0]
    torch_z = model.eval()(frames, actions).numpy()
    return float(np.abs(onnx_z - torch_z).max()), float(np.abs(torch_z).max())


def official_check(path):
    """Run the challenge's own test_submission.check (prints its report). -> bool"""
    sys.path.insert(0, str(HERE / "challenge"))
    try:
        import test_submission
        return bool(test_submission.check(str(path)))
    finally:
        sys.path.pop(0)


def validate(model, path):
    ok = True
    size = os.path.getsize(path)
    size_ok = size <= MAX_BYTES
    print(f"[{' ok ' if size_ok else 'FAIL'}] size {size / 2**20:.2f} MiB (cap 20 MiB, {size:,} bytes)")
    ok &= size_ok
    diff, scale = parity(model, path)
    parity_ok = diff <= 1e-3 * max(1.0, scale)
    print(f"[{' ok ' if parity_ok else 'FAIL'}] ONNX vs PyTorch max |diff| {diff:.2e} (output scale {scale:.2f})")
    ok &= parity_ok
    print("\nOfficial checker (challenge/test_submission.py):")
    ok &= official_check(path)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from diagnostics import load_world_model
    model = load_world_model(args.ckpt)
    out = export_onnx(model, args.out)
    print(f"wrote {out}")
    ok = validate(model, out)
    print("\nExport valid (format and contract). Check quality with diagnostics.py before submitting."
          if ok else "\nExport INVALID: do not submit.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
