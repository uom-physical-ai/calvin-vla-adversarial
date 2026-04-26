#!/bin/bash
#SBATCH --job-name=ft_rdvla_calvin
#SBATCH --partition=gpu-l40s-preempt,gpu-l40s,gpu-a100-preempt,gpu-a100,gpu-h100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:SIGTERM@120
#SBATCH --output=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_finetune/rdvla_%j.out
#SBATCH --error=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_finetune/rdvla_%j.err

set -euo pipefail
source ~/.bashrc
export CALVIN_WORK=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace
source $CALVIN_WORK/venv_rdvla/bin/activate

trap 'touch $CALVIN_WORK/ckpts/rdvla/STOP_REQUESTED; sleep 110; exit 0' SIGTERM

echo "=== RD-VLA fine-tuning job started: $(date), node=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Auto-detect GPU; use K=12 on H100 (80 GB), K=8 fallback on A100 (40 GB)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$GPU_MEM" -ge 70000 ]; then
    K_ITERS=12
    PER_GPU_BATCH=4
    GRAD_ACCUM=8
    echo "H100 detected: K=12, batch=4, accum=8"
else
    K_ITERS=8
    PER_GPU_BATCH=2
    GRAD_ACCUM=16
    echo "A100/L40S detected: using K=8, batch=2, accum=16"
fi

cd $CALVIN_WORK/code/scripts/finetune
python finetune_rdvla_calvin.py \
    --resume_if_exists \
    --ckpt_dir $CALVIN_WORK/ckpts/rdvla \
    --data_root $CALVIN_WORK/data/calvin/task_D_D \
    --log_dir $CALVIN_WORK/logs/calvin_finetune \
    --k_iters $K_ITERS \
    --per_gpu_batch $PER_GPU_BATCH \
    --grad_accum $GRAD_ACCUM \
    --wandb_project calvin-finetune \
    --wandb_run_name rdvla \
    --wandb_offline

echo "=== RD-VLA job done: $(date) ==="
