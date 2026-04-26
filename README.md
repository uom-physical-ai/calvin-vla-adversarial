# CALVIN VLA Adversarial Probe

Code and results for the CALVIN cross-benchmark validation in:

> **"Reasoning as a Double-Edged Sword: Vulnerability and Defense in VLA Pipelines"**  
> NeurIPS 2026 (submission May 2026)  
> University of Melbourne Physical AI Group

This repo contains the fine-tuning scripts, adversarial probe scripts, and numerical results
for three VLA models fine-tuned on CALVIN task_D_D and probed under Gaussian image perturbations.

## Models

| Model | Architecture | Reasoning type | HF checkpoint |
|-------|-------------|----------------|---------------|
| DeepThinkVLA (DT) | PaliGemma-3B + LoRA | Text CoT | [uom-physical-ai/calvin-deepthinkvla-lora-epoch1](https://huggingface.co/uom-physical-ai/calvin-deepthinkvla-lora-epoch1) |
| OpenVLA-OFT | OpenVLA-7B + LoRA | None (direct action) | [uom-physical-ai/calvin-openvla-oft-lora-epoch0](https://huggingface.co/uom-physical-ai/calvin-openvla-oft-lora-epoch0) |
| RD-VLA (k=8) | OpenVLA-7B recurrent | Latent iterative | [uom-physical-ai/calvin-rdvla-lora-epoch0](https://huggingface.co/uom-physical-ai/calvin-rdvla-lora-epoch0) |

## Key result

RD-VLA's actions deviate **4–8× less** than DT and OFT under identical Gaussian image perturbations on CALVIN (σ ∈ {0.05, 0.10, 0.20}).

| σ | DT mean_RAS | OFT mean_RAS | RD-VLA mean_RAS |
|---|-------------|--------------|-----------------|
| 0.05 | 0.0974 | 0.1183 | **0.0158** |
| 0.10 | 0.1761 | 0.2211 | **0.0272** |
| 0.20 | 0.2969 | 0.3588 | **0.0673** |

Full results: [`results/`](results/) and [`RESULTS.md`](RESULTS.md).

## Repository structure

```
scripts/
  finetune/
    finetune_dt_calvin.py       # DT fine-tune script (PaliGemma-3B LoRA)
    finetune_oft_calvin.py      # OFT fine-tune script (OpenVLA-7B LoRA)
    finetune_rdvla_calvin.py    # RD-VLA fine-tune script (OpenVLA-7B recurrent LoRA)
    sbatch_dt.sh                # SLURM launcher — DT (4× GPU)
    sbatch_oft.sh               # SLURM launcher — OFT (4× GPU)
    sbatch_oft_single.sh        # SLURM launcher — OFT (1× GPU, for short resume runs)
    sbatch_rdvla.sh             # SLURM launcher — RD-VLA (4× GPU)
  eval/
    probe_adversarial_dt_calvin.py      # adversarial probe — DT
    probe_adversarial_oft_calvin.py     # adversarial probe — OFT
    probe_adversarial_rdvla_calvin.py   # adversarial probe — RD-VLA
    eval_clean_calvin.py                # clean rollout evaluator
    sbatch_probe_{dt,oft,rdvla}_calvin.sh  # SLURM launchers for probes
results/
  dt_epoch1_adv_probe.json
  oft_epoch0_adv_probe.json
  rdvla_epoch0_adv_probe.json
RESULTS.md          # full methodology, numbers, and interpretation
THIRD_PARTY.md      # upstream repos and commit SHAs
requirements_dt.txt
requirements_oft.txt   # also used for RD-VLA
```

## Setup

### 1. Dataset

Download CALVIN task_D_D from the [upstream repo](https://github.com/mees/calvin):

```bash
git clone https://github.com/mees/calvin.git
cd calvin && bash dataset/download_data.sh --split D
```

### 2. Environments

**DT (PaliGemma-3B):**
```bash
python -m venv venv_dt && source venv_dt/bin/activate
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements_dt.txt
pip install -e path/to/DeepThinkVLA   # see THIRD_PARTY.md for commit SHA
```

**OFT / RD-VLA (OpenVLA-7B):**
```bash
python -m venv venv_oft && source venv_oft/bin/activate
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install git+https://github.com/moojink/transformers-openvla-oft.git@bc339d9ad707454c0c115970db43c260067c61ab
pip install -r requirements_oft.txt
pip install -e path/to/openvla-oft   # see THIRD_PARTY.md for commit SHA
pip install -e path/to/rd-vla        # for RD-VLA
```

### 3. Fine-tune

Edit the `CALVIN_WORK` path in each sbatch script, then:

```bash
sbatch scripts/finetune/sbatch_dt.sh
sbatch scripts/finetune/sbatch_oft.sh
sbatch scripts/finetune/sbatch_rdvla.sh
```

Each script resumes automatically if checkpoints exist (`--resume_if_exists`).

### 4. Probe

```bash
sbatch scripts/eval/sbatch_probe_dt_calvin.sh
sbatch scripts/eval/sbatch_probe_oft_calvin.sh
sbatch scripts/eval/sbatch_probe_rdvla_calvin.sh
```

Output: `$CALVIN_WORK/data/calvin_probe/{dt,oft,rdvla}_epoch*_adv_probe.json`

## Citation

If you use this code or results, please cite the paper (BibTeX to be added upon acceptance).

## License

Code in `scripts/` is released under MIT. See `THIRD_PARTY.md` for upstream licenses.
