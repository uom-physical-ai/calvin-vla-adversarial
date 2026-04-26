#!/bin/bash
#SBATCH --job-name=ft_oft_calvin_1gpu
#SBATCH --partition=gpu-l40s-preempt,gpu-l40s,gpu-a100-preempt,gpu-a100,gpu-h100
#SBATCH --account=punim2198
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:SIGTERM@120
#SBATCH --output=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_finetune/oft_%j.out
#SBATCH --error=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_finetune/oft_%j.err

set -euo pipefail
source ~/.bashrc
export CALVIN_WORK=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace
source $CALVIN_WORK/venv_oft/bin/activate

trap 'touch $CALVIN_WORK/ckpts/oft/STOP_REQUESTED; sleep 110; exit 0' SIGTERM

echo "=== OFT fine-tuning job started (1 GPU): $(date), node=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd $CALVIN_WORK/code/scripts/finetune
torchrun --nproc_per_node=1 --master_port=29500 finetune_oft_calvin.py \
    --resume_if_exists \
    --ckpt_dir $CALVIN_WORK/ckpts/oft \
    --data_root $CALVIN_WORK/data/calvin/task_D_D \
    --log_dir $CALVIN_WORK/logs/calvin_finetune \
    --wandb_project calvin-finetune \
    --wandb_run_name oft \
    --wandb_offline

echo "=== OFT job done: $(date) ==="
