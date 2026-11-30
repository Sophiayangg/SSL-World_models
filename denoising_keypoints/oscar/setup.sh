#!/bin/bash
# One-time setup on Oscar (run on the login node; light work only). Works wherever the folder is.
set -e
cd "$(dirname "$0")/.."
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy pillow onnx onnxruntime scikit-learn
# Oscar's GPU driver supports CUDA 12.9: install a CUDA 12.x PyTorch build (the default PyPI wheel needs CUDA 13).
for cu in cu129 cu128 cu126; do
  uv pip install torch --index-url https://download.pytorch.org/whl/$cu && break
done
mkdir -p corpus logs runs
[ -f corpus/train.npz ] || unzip -o train.zip -d corpus
ls -lh corpus
python -c "import torch, onnxruntime, sklearn; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'ok')"
echo "Setup done. Submit training with:  sbatch oscar/train_gpu.sbatch"
