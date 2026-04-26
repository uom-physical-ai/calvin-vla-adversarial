#!/bin/bash
#SBATCH --job-name=probe_rdvla_calvin
#SBATCH --partition=gpu-l40s-preempt,gpu-l40s,gpu-a100-preempt,gpu-a100,gpu-h100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_eval/probe_rdvla_%j.out
#SBATCH --error=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_eval/probe_rdvla_%j.err

set -euo pipefail
source ~/.bashrc
export CALVIN_WORK=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace
source $CALVIN_WORK/venv_rdvla/bin/activate

mkdir -p $CALVIN_WORK/logs/calvin_eval
mkdir -p $CALVIN_WORK/data/calvin_probe

echo "=== RD-VLA adversarial probe started: $(date), node=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

CKPT=$CALVIN_WORK/ckpts/rdvla/step16151

echo "Using checkpoint: $CKPT"

python $CALVIN_WORK/code/scripts/eval/probe_adversarial_rdvla_calvin.py \
    --checkpoint  "$CKPT" \
    --model_id    openvla/openvla-7b \
    --data_root   $CALVIN_WORK/data/calvin/task_D_D \
    --output      $CALVIN_WORK/data/calvin_probe/rdvla_epoch0_adv_probe.json \
    --n_samples   300 \
    --sigmas      0.05 0.1 0.2 \
    --seed        42

echo "=== RD-VLA adversarial probe done: $(date) ==="
