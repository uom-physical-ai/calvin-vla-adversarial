#!/bin/bash
#SBATCH --job-name=ft_dt_calvin
#SBATCH --partition=gpu-l40s-preempt,gpu-l40s,gpu-a100-preempt
#SBATCH --account=punim2198
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:SIGTERM@120
#SBATCH --output=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_finetune/dt_%j.out
#SBATCH --error=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/logs/calvin_finetune/dt_%j.err

set -euo pipefail
source ~/.bashrc
export CALVIN_WORK=/data/scratch/projects/punim2198/tonytrinh/calvin_workspace
source $CALVIN_WORK/venv_dt/bin/activate

trap 'touch $CALVIN_WORK/ckpts/dt/STOP_REQUESTED; sleep 110; exit 0' SIGTERM

echo "=== DT fine-tuning job started: $(date), node=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

COT_CORPUS=$CALVIN_WORK/data/calvin_cot_corpus.jsonl
COT_ARG=""
if [ -f "$COT_CORPUS" ]; then
    COT_ARG="--cot_corpus $COT_CORPUS"
    echo "Using CoT corpus: $COT_CORPUS"
else
    echo "No CoT corpus found; training without CoT"
fi

cd $CALVIN_WORK/code/scripts/finetune
python finetune_dt_calvin.py \
    --resume_if_exists \
    --ckpt_dir $CALVIN_WORK/ckpts/dt \
    --data_root $CALVIN_WORK/data/calvin/task_D_D \
    --log_dir $CALVIN_WORK/logs/calvin_finetune \
    --wandb_project calvin-finetune \
    --wandb_run_name dt \
    --wandb_offline \
    $COT_ARG

echo "=== DT job done: $(date) ==="
