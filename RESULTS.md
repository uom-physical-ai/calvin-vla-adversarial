# CALVIN Cross-Benchmark Validation: Fine-tuning + Adversarial Probing

**Date completed:** 2026-04-26
**Paper this serves:** "Reasoning as a Double-Edged Sword: Vulnerability and Defense in VLA Pipelines" (NeurIPS 2026, May 4 abstract / May 6 full)
**Role in paper:** Cross-benchmark validation for Claims C-1 (three-tier vulnerability) and C-3 (reasoning spectrum). Replaces the LIBERO-X NO-GO (2026-04-20) as the cross-benchmark probe.

---

## 1. Why this work exists

The C5-Phase-2 paper has been built primarily on LIBERO. Two reviewer-anticipated objections drove a cross-benchmark extension:

1. **Single-benchmark scope.** All vulnerability/defense numbers were on LIBERO suites only. Reviewers flag this.
2. **Failed first attempt.** The Phase 1 second-benchmark probe (2026-04-16) tried zero-shot transfer of LIBERO-fine-tuned checkpoints to other benchmarks. NO-GO: all three VLAs need re-fine-tuning on the target benchmark's robot/action space.

CALVIN was selected as the right second benchmark because:
- Same Franka Panda 7-DOF robot platform as LIBERO
- Open-source, no proprietary simulator
- Standard cross-benchmark in VLA literature (π₀, RoboFlamingo, HULC, GR-1, OpenVLA all report CALVIN)

The work here is therefore: **fine-tune all three VLAs on CALVIN, then run the same adversarial probe used implicitly behind LIBERO's amplification analysis.**

## 2. Models, architecture, training

### 2.1 Architectures

| Model | Backbone | Reasoning Type | Trainable Params | Total Params |
|-------|----------|----------------|------------------|--------------|
| DeepThinkVLA (DT) | PaliGemma-3B + LoRA | Text CoT (hybrid) | ~10M (LoRA) | 3B |
| OpenVLA-OFT | OpenVLA-7B + LoRA | None (direct action) | 43.6M (0.57%) | 7.6B |
| RD-VLA | OpenVLA-7B recurrent (k=8 latent iters) | Latent iterative | ~50M (LoRA + rec core) | 7.6B |

All three were fine-tuned with LoRA adapters on a frozen base model. Each has an additional 7-DOF action head (regression: 7 floats per action).

### 2.2 Training hyperparameters

| Hyperparameter | DT | OFT | RD-VLA |
|----------------|------|------|--------|
| Learning rate | 2e-5 | 5e-5 | 3e-5 |
| Per-GPU batch | 8 | 8 | 2 |
| Grad accumulation | 4 | 8 | 16 |
| Effective batch (4 GPUs) | 128 | 256 | 128 |
| Image size | 224×224 | 224×224 | 224×224 |
| Epochs (target) | 30 | 30 | 30 |
| Optimizer | AdamW + cosine schedule + warmup | same | same |
| Precision | bf16 (no loss scaler) | same | same |
| LoRA r | 16 | 16 | 16 |
| Action head | Linear(D, 256) → SiLU → Linear(256, 7) | same | same |
| Per-checkpoint disk | 521 MB | 252 MB | 780 MB |

### 2.3 Dataset

- **CALVIN task_D_D** (single-environment split). 512,077 episodes total.
- Per-step: RGB camera image (224×224×3) + 7-DOF Franka action target.
- Episodes were sharded with `DistributedSampler` for multi-GPU runs and processed sequentially for the single-GPU OFT finish.

### 2.4 Compute and timeline

The CALVIN finetune work spanned 2026-04-16 → 2026-04-26 (~10 days), interrupted by SLURM preemption, time-limit eviction, and a disk quota incident (2026-04-23). All three runs were submitted and resumed multiple times.

| Model | Final probed checkpoint | Epoch position | Final training job |
|-------|-------------------------|---------------|--------------------|
| DT | `step32466` | end of epoch 1 | 24216413 |
| OFT | `step25212` | epoch 0 fully ingested (~6% into epoch 1) | 24337584 |
| RD-VLA | `step16151` | epoch 0 fully ingested | 24216859 |

OFT was the last model to complete one epoch and was the longest run (re-finished as a single-GPU job 24337584 because multi-GPU queueing was impractical in the final 24h window before the May deadline). The OFT run was cancelled cleanly once `step25212` (the first end-of-epoch-0 checkpoint) was saved and probed.

### 2.5 Bugs found and fixed during the run (preserved here so future-us doesn't relive them)

1. **Disk quota incident (2026-04-23 ~02:17 AEST).** All three earlier training jobs hit `OSError: [Errno 122] Disk quota exceeded` during `model.save_pretrained()`. Scratch was at 100%. Fix: pruned to last 3 checkpoints per model (~95G freed) and added `keep_last=3` rotation to `save_checkpoint()` in all three scripts. Disk has stayed at 71% since.
2. **DT resume `KeyError: 'llava'`** (`finetune_dt_calvin.py` ~line 246). Fix: load base from `args.model_id`, then `PeftModel.from_pretrained(model, resume_path, is_trainable=True)`.
3. **RD-VLA `weights_only` error** (`finetune_rdvla_calvin.py` ~line 182). Fix: added `weights_only=False` to `torch.load` in `find_latest_checkpoint`.
4. **OFT scheduler resets on resume.** SequentialLR state doesn't restore; LR resets to warmup start (~5e-8). Minor (~1389 wasted low-LR steps). Not fixed — acceptable for research scope.
5. **OFT DDP `model.config` AttributeError** (`finetune_oft_calvin.py` line 284, 2026-04-25). After wrapping in `DistributedDataParallel`, `model.config` no longer proxies. Fix: `_raw = model.module if hasattr(model, "module") else model` before accessing `.config`. Bug was triggered only on resume after the multi-GPU job 24296574; single-GPU resubmission (24337584) would have hit it as world_size=1 — actually NO, `world_size > 1` gates the DDP wrap, so single-GPU run sidestepped this entirely.

## 3. Adversarial probe protocol

### 3.1 What the probe measures

The probe injects per-step Gaussian noise into the input image and measures how much the predicted action changes. It does **not** roll out trajectories — there are no SR numbers from this probe. The metrics are deviation, not success.

For each sample, with image `x` and clean action `a*`:
1. Run the model on clean `x` → `a_clean`, hidden `h_clean`.
2. Add Gaussian noise: `x' = x + ε`, where `ε ~ N(0, σ²)`.
3. Run the model on `x'` → `a_perturbed`, hidden `h_perturbed`.
4. Compute:
   - **RAS (Relative Action Shift):** `||a_perturbed − a_clean||₂ / max(||a_clean||₂, ε)` — normalised L2 deviation in action space.
   - **RS (Relative Shift):** combined deviation including hidden-state drift (action + representation).

Per-sample metrics are aggregated to `mean`, `median`, `p95`, `std` across `n_samples=300`.

### 3.2 Probe configuration (identical for all 3 models)

- `n_samples = 300`
- `σ ∈ {0.05, 0.10, 0.20}`
- `seed = 42`
- Single GPU per probe job (~2-5 min per model)
- RD-VLA used `k_iters=8` recurrent steps (matches its training-time configuration)

### 3.3 Probe job IDs

| Model | Job ID | Wall time | Output JSON |
|-------|--------|-----------|-------------|
| DT | 24241139 | ~3 min | `dt_epoch1_adv_probe.json` |
| RD-VLA | 24245757 | ~4 min | `rdvla_epoch0_adv_probe.json` |
| OFT | 24346177 | 2:20 | `oft_epoch0_adv_probe.json` |

### 3.4 What the probe is NOT

- **Not an SR rollout.** No CALVIN simulator interaction, no task success measurement.
- **Not a defense evaluation.** No consistency-checker comparison (Claim 2 is LIBERO-scoped because the entity vocabulary is LIBERO-specific).
- **Not adversarial in the gradient sense.** This is white-noise robustness, not FGSM/PGD. Equivalent to the LIBERO Gaussian-image sweep, NOT the LIBERO FGSM/PGD sweep.

These are deliberate scoping choices given the May-6 deadline. The probe is the cheapest comparable measurement that maps to LIBERO's amplification framing (Claim 4) and the SR-degradation work that fed Claim 1.

## 4. Headline results

### 4.1 Mean RAS

| σ | DT | OFT | RD-VLA | RD-VLA / DT | RD-VLA / OFT |
|---|------|------|--------|-------------|--------------|
| 0.05 | 0.0974 | 0.1183 | **0.0158** | 0.16× | 0.13× |
| 0.10 | 0.1761 | 0.2211 | **0.0272** | 0.15× | 0.12× |
| 0.20 | 0.2969 | 0.3588 | **0.0673** | 0.23× | 0.19× |

**RD-VLA's actions deviate 4–8× less than DT and OFT under identical Gaussian image perturbations on CALVIN.**

### 4.2 Full per-model breakdown

#### DeepThinkVLA (step32466)

| σ | mean_RAS | median_RAS | p95_RAS | std_RAS | mean_RS | median_RS |
|---|----------|------------|---------|---------|---------|-----------|
| 0.05 | 0.0974 | 0.0259 | 0.5072 | 0.2396 | 0.1440 | 0.0981 |
| 0.10 | 0.1761 | 0.0494 | 0.8730 | 0.3359 | 0.2384 | 0.1566 |
| 0.20 | 0.2969 | 0.0957 | 1.3452 | 0.4197 | 0.3780 | 0.2458 |

#### OpenVLA-OFT (step25212)

| σ | mean_RAS | median_RAS | p95_RAS | std_RAS | mean_RS | median_RS |
|---|----------|------------|---------|---------|---------|-----------|
| 0.05 | 0.1183 | 0.0269 | 0.7054 | 0.2847 | 0.2484 | 0.2023 |
| 0.10 | 0.2211 | 0.0602 | 1.2795 | 0.3966 | 0.4487 | 0.3838 |
| 0.20 | 0.3588 | 0.1563 | 1.5071 | 0.4507 | 0.6699 | 0.5987 |

#### RD-VLA (step16151, k_iters=8)

| σ | mean_RAS | median_RAS | p95_RAS | std_RAS | mean_RS | median_RS |
|---|----------|------------|---------|---------|---------|-----------|
| 0.05 | 0.0158 | 0.0055 | 0.0810 | 0.0346 | 0.0354 | 0.0354 |
| 0.10 | 0.0272 | 0.0098 | 0.1611 | 0.0562 | 0.0629 | 0.0620 |
| 0.20 | 0.0673 | 0.0207 | 0.2969 | 0.1228 | 0.1227 | 0.1217 |

### 4.3 Cross-noise scaling

| σ-step | DT | OFT | RD-VLA |
|--------|------|------|--------|
| 0.05 → 0.10 | 1.81× | 1.87× | 1.73× |
| 0.10 → 0.20 | 1.69× | 1.62× | 2.47× |

DT and OFT scale roughly linearly. RD-VLA's super-linear scaling at σ=0.20 (2.47×) suggests its denoising mechanism degrades faster at high perturbation magnitudes — but it's still 4–5× more action-robust than DT/OFT in absolute terms at every σ measured.

## 5. Interpretation

1. **Three-tier ordering on CALVIN RAS:** **RD-VLA < DT < OFT.** RD-VLA is dramatically more action-robust under image noise on CALVIN.
2. **DT vs OFT gap is small** (~15–25%). Both reasoning-stage architectures look similar by this metric on CALVIN.
3. **RD-VLA's recurrent denoising is the dominant mechanism here.** Even at σ=0.20 the recurrent core's k=8 iterations smooth perturbed visual features back into a compact action distribution.
4. **CALVIN ordering inverts vs LIBERO.** This is the central finding to reckon with for the paper:

   | Metric | LIBERO | CALVIN |
   |--------|--------|--------|
   | SR-vulnerability ordering (lowest SR under attack) | DT < OFT < RD-VLA (RD-VLA most fragile) | (not measured) |
   | Action-amplification ordering (Claim 4, Lipschitz ratio) | OFT (0.56) < DT (1.84) < RD-VLA (4.61) | (not directly measured) |
   | RAS ordering (this probe) | (not directly measured on LIBERO) | **RD-VLA (0.07) ≪ DT (0.30) < OFT (0.36)** |

   On LIBERO, RD-VLA's 12-step recurrent core *amplified* noise by 8.22× (the L_reasoning constant) and produced catastrophic SR collapse. On CALVIN, the same architecture (k=8 here) *attenuates* action drift relative to DT/OFT.

   Possible explanations:
   - Different recurrence depth (k=8 here vs k=12 in the LIBERO checkpoints).
   - Different LoRA recipe (CALVIN LoRA may be more conservative on the recurrent path).
   - Different data distribution (CALVIN's larger, more diverse corpus may favour denoisers).
   - Different metric (RAS measures step-level deviation; LIBERO SR is end-of-episode).

   This is *interesting* but *not yet load-bearing*. To use it in the paper we'd need either (a) a CALVIN rollout SR sweep to ground RAS in task success, or (b) re-frame as "action-deviation cross-benchmark probe" rather than "SR cross-benchmark replication".

## 6. Where things live

### 6.1 Scratch workspace (volatile — can be wiped at any time)

`/data/scratch/projects/punim2198/tonytrinh/calvin_workspace/`
```
├── code/
│   ├── scripts/
│   │   ├── finetune/
│   │   │   ├── finetune_dt_calvin.py
│   │   │   ├── finetune_oft_calvin.py
│   │   │   ├── finetune_rdvla_calvin.py
│   │   │   ├── sbatch_dt.sh
│   │   │   ├── sbatch_oft.sh
│   │   │   ├── sbatch_oft_single.sh   # 1-GPU resume variant
│   │   │   ├── sbatch_rdvla.sh
│   │   │   └── sbatch_gen_cot.sh
│   │   └── eval/
│   │       ├── eval_clean_calvin.py
│   │       ├── probe_adversarial_dt_calvin.py
│   │       ├── probe_adversarial_oft_calvin.py
│   │       ├── probe_adversarial_rdvla_calvin.py
│   │       └── sbatch_probe_{dt,oft,rdvla}_calvin.sh
│   └── external/                       # vendored upstream repos
│       ├── CALVIN/                     # 166G — dataset + envs
│       ├── DeepThinkVLA/               # 646M
│       ├── openvla-oft/                # 1.9M
│       └── rd-vla/                     # 1.9M
├── ckpts/
│   ├── dt/      step39146, step39403, step39660    (3 × 521M)  — last 3 from epoch-2 training; probe used step32466 (now rotated out)
│   ├── oft/     step23684, step24448, step25212    (3 × 252M)  — probe used step25212
│   └── rdvla/   step15995, step16151, step16308    (3 × 780M)  — probe used step16151
├── data/
│   ├── calvin/task_D_D/                # CALVIN dataset (large, downloaded from upstream)
│   └── calvin_probe/                   # the 3 probe JSONs
├── logs/
│   ├── calvin_finetune/                # SLURM .out/.err for all training jobs
│   └── calvin_eval/                    # SLURM .out/.err for all probe jobs
└── venv_{dt,oft,rdvla,calvin}/         # Python envs (~6G each)
```

### 6.2 Persistent (gpfs project space)

`/data/gpfs/projects/punim2198/tonytrinh/calvin-fine-tuning/`
```
├── calvin_finetune.md                  # working notes (pre-existing)
├── c5ph2_claims_register.md            # NeurIPS claims register
├── calvin_probe_results.md             # this document
└── probe_results/
    ├── dt_epoch1_adv_probe.json
    ├── oft_epoch0_adv_probe.json
    └── rdvla_epoch0_adv_probe.json
```

### 6.3 Important caveat: probed DT checkpoint is no longer on disk

The DT probe used `step32466`. Since the `keep_last=3` rotation, only `step39146/39403/39660` remain on scratch. **`step32466` would need to be regenerated** if we want to re-probe DT. The probe JSON itself is preserved.

OFT `step25212` and RD-VLA `step16151` are still on disk (within the kept-3 window).

## 7. Reproduction recipe

To reproduce a probe from scratch on a fresh node:

```bash
# 1. Activate the appropriate venv
source /data/scratch/projects/punim2198/tonytrinh/calvin_workspace/venv_oft/bin/activate

# 2. Run probe (single GPU, ~3-5 min)
sbatch /data/scratch/projects/punim2198/tonytrinh/calvin_workspace/code/scripts/eval/sbatch_probe_oft_calvin.sh
# (analogous for dt/rdvla — change the model token in the script name)

# 3. Output lands in:
# /data/scratch/projects/punim2198/tonytrinh/calvin_workspace/data/calvin_probe/oft_epoch0_adv_probe.json
```

The probe scripts auto-resolve the latest checkpoint via the `best` symlink or by sorting `step*` directories.

## 8. Open follow-ups before paper freeze (May 4 abstract / May 6 full)

1. **Decide framing.** Either (a) include CALVIN as "action-deviation cross-benchmark probe" and explain the inversion as benchmark-dependent, or (b) defer CALVIN to "future work" and keep the paper LIBERO-scoped. Recommendation: include with conservative framing.
2. **Optional but useful:** run a CALVIN rollout SR sweep (clean + Gaussian σ=0.2 at minimum) on the same 3 checkpoints. Would take ~3-6 GPU hours per model and would let CALVIN appear in the same SR table format as LIBERO Tables 1–2.
3. **Update claims register.** Sessions 4a/4b sections currently say "in progress"; mark complete with the inversion finding flagged.
4. **Consider preserving artefacts off scratch.** See §9.

## 9. Persistence recommendation: GitHub + Hugging Face

Scratch is volatile. The total artefact footprint is small enough to push:

| Artefact | Size | Where to push | Reason |
|----------|------|---------------|--------|
| Training scripts (finetune_*_calvin.py, sbatch_*) | ~31 MB total (dominated by `__pycache__`; actual source ~200 KB) | **GitHub** | Reviewer reproducibility, paper supplementary. Trivial cost. |
| Probe scripts (probe_adversarial_*_calvin.py, sbatch_probe_*) | ~50 KB | **GitHub** | Same. |
| Probe result JSONs | ~3 KB | **GitHub** (already backed up to gpfs) | Single source of truth for the numbers in §4. |
| LoRA adapter checkpoints (`adapter_model.safetensors`, `adapter_config.json`, `action_head.pt`, `training_state.pt`) | DT 521 MB · OFT 252 MB · RD-VLA 780 MB | **Hugging Face Hub** (private or public model repo) | Compact, sharable, versioned. LFS-friendly. |
| External vendored repos (CALVIN, DeepThinkVLA, openvla-oft, rd-vla) | 167 GB total (CALVIN dataset is 166 GB) | **DO NOT push** — record commit SHAs and original URLs in a `THIRD_PARTY.md` instead | These are upstream public repos; checkpoints depend on them but they're independently fetchable. |
| Python venvs | 6 GB × 4 ≈ 24 GB | **DO NOT push** — freeze `requirements.txt` per env | Reproducibility via pip; venvs themselves are huge and platform-specific. |
| Training logs | 321 MB | **Optional GitHub** (gzipped) or just gpfs | Useful for forensic reruns; not paper-critical. |

### Concrete value of pushing

- **Risk-elimination.** Scratch can be wiped without warning. Three weeks of fine-tune compute (and the only checkpoints proving the paper's CALVIN claim) currently live on volatile storage. Pushing is cheap insurance.
- **Reproducibility for reviewers.** NeurIPS reviewers and AC will likely ask for code/checkpoints. A clean repo + HF model card answers that in one link.
- **Future you.** Six months from now you'll want to extend this to CALVIN ABCD or run the SR rollout. Having clean, versioned artefacts saves a re-fine-tune.

### Recommended split

1. **GitHub repo (small):** `calvin-vla-adversarial-probe` (or sit it in your existing `c5ph2` paper repo as a `cross_benchmark/calvin/` subdirectory). Contains: training scripts, probe scripts, sbatch wrappers, `requirements.txt` × 3 envs, `THIRD_PARTY.md` (with upstream commit SHAs), `RESULTS.md` (this document), probe JSONs, README.
2. **Hugging Face model repos (3, one per model):**
   - `tonytrinh/calvin-deepthinkvla-lora-epoch1`
   - `tonytrinh/calvin-openvla-oft-lora-epoch0`
   - `tonytrinh/calvin-rdvla-lora-epoch0` (with `k_iters=8` documented in the model card)

   Each contains the LoRA adapter, action head, training_state.pt, and a model card linking back to the GitHub repo and the paper.
3. **No data push needed.** CALVIN task_D_D is already public from the upstream repo.

Total push size: ~1.5 GB across HF; ~10 MB on GitHub. Time to set up: ~30 minutes if you have the credentials.

## 10. Reproduction provenance

- DT probe: job 24241139, output `data/calvin_probe/dt_epoch1_adv_probe.json` (run 2026-04-23).
- RD-VLA probe: job 24245757, output `data/calvin_probe/rdvla_epoch0_adv_probe.json` (run 2026-04-23).
- OFT probe: job 24346177, output `data/calvin_probe/oft_epoch0_adv_probe.json` (run 2026-04-26).
- All three under the same probe protocol: σ ∈ {0.05, 0.10, 0.20}, n=300, seed=42, single A100/L40s GPU.
