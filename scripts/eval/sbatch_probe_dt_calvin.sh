#!/bin/bash
#SBATCH --job-name=probe_dt_calvin
#SBATCH --partition=gpu-l40s-preempt,gpu-l40s,gpu-a100-preempt,gpu-a100,gpu-h100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=01:30:00
#SBATCH --output=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_eval/probe_dt_%j.out
#SBATCH --error=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_eval/probe_dt_%j.err

set -euo pipefail
source ~/.bashrc
export CALVIN_WORK=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace
source $CALVIN_WORK/venv_dt/bin/activate

mkdir -p $CALVIN_WORK/logs/calvin_eval
mkdir -p $CALVIN_WORK/data/calvin_probe

echo "=== DT adversarial probe started: $(date), node=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

CKPT_DIR=$CALVIN_WORK/ckpts/dt

# Resolve checkpoint: use best symlink (points to final epoch-0 checkpoint)
if [ -L "$CKPT_DIR/best" ]; then
    CKPT=$(readlink -f "$CKPT_DIR/best")
else
    # Fall back to highest step directory
    CKPT=$(ls -d $CKPT_DIR/step* 2>/dev/null | \
           awk -F'step' '{print $2, $0}' | sort -n | tail -1 | awk '{print $2}')
fi

echo "Using checkpoint: $CKPT"

python $CALVIN_WORK/code/scripts/eval/probe_adversarial_dt_calvin.py \
    --checkpoint  "$CKPT" \
    --data_root   $CALVIN_WORK/data/calvin/task_D_D \
    --output      $CALVIN_WORK/data/calvin_probe/dt_epoch1_adv_probe.json \
    --n_samples   300 \
    --sigmas      0.05 0.1 0.2 \
    --warmup_steps 500 \
    --warmup_batch 16 \
    --seed        42

echo "=== DT adversarial probe done: $(date) ==="
