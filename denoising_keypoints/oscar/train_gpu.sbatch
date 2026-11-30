#!/bin/bash
# GPU training + local proxy evaluation on Oscar.
#   sbatch oscar/train_gpu.sbatch                          -> 30000 steps, batch 128
#   STEPS=20000 EXTRA="--test-fraction 0.1" sbatch oscar/train_gpu.sbatch  -> other settings
#SBATCH -J world_model
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -n 4
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"   # submit from the world_model folder
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
OUT=runs/run${TAG:+_$TAG}_gpu_${SLURM_JOB_ID}
python -u train.py --corpus corpus --out $OUT --device cuda \
  --steps ${STEPS:-30000} --batch-size ${BATCH:-128} --threads 4 --eval-every 1000 ${EXTRA}
python proxy_eval.py $OUT/model.onnx --split-from $OUT/config.json --out $OUT/proxy_eval.json || echo "(no validation set to score)"
if python -c "import json,sys; sys.exit(0 if json.load(open('$OUT/config.json')).get('test_episodes') else 1)"; then
  echo "TEST SET SCORES:"
  python proxy_eval.py $OUT/model.onnx --split-from $OUT/config.json --split-key test_episodes --out $OUT/proxy_test.json
fi
echo "DONE: $OUT"
