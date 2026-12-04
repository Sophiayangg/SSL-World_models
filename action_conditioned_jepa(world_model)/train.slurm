#!/bin/bash
#SBATCH --job-name=action_jepa
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/jepa_%j.out
#SBATCH --error=logs/jepa_%j.err

# Train -> export to ONNX -> official checker -> quality gates on the held-out test split.
# Submit from this directory:   sbatch train.slurm
# Extra train.py flags pass through, e.g. the EMA A/B run:   sbatch train.slurm --ema
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../.venv/bin/activate

RUN_DIR="runs/${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"

# Site policy: large I/O from node-local scratch. Copy the 3.1 GB corpus there; remove it on exit.
LOCAL="${TMPDIR:-/tmp}/jepa_${SLURM_JOB_ID}"
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
cp ../train.npz "$LOCAL/"

nvidia-smi

python -u train.py --data "$LOCAL/train.npz" --out-dir "$RUN_DIR" --workers 6 "$@"

python -u export.py --ckpt "$RUN_DIR/best.pth" --out "$RUN_DIR/model.onnx"

python -u diagnostics.py --model "$RUN_DIR/model.onnx" --data "$LOCAL/train.npz" --split test --n 2048 \
    --threads 8 --json "$RUN_DIR/diagnostics_test.json" \
    || echo "[warn] quality gates failed (report above): do not submit this model"
