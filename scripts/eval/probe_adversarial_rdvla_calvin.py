"""
Adversarial visual probe for RD-VLA (OpenVLA-7B + RecurrentActionCore) on CALVIN.

Same RAS/RS metrics as probe_adversarial_dt_calvin.py.

Key differences from DT probe:
  - Base model: openvla/openvla-7b loaded via importlib (OpenVLAForActionPrediction)
  - LoRA adapter loaded via PeftModel
  - Input: 6-channel pixel_values = cat([static_norm, gripper_norm], dim=0)
    with Prismatic normalisation (mean=[0.481,0.457,0.408], std=[0.268,0.261,0.275])
  - Noise added to static channel after normalisation (same convention as DT probe)
  - Action computed via RecurrentActionCore (K GRU iterations) loaded from rec_core.pt
  - k_iters read from checkpoint's training_state.pt["meta"]["k_iters"] (default 8)

Usage:
    python probe_adversarial_rdvla_calvin.py \
        --checkpoint $CALVIN_WORK/ckpts/rdvla/step16151 \
        --data_root  $CALVIN_WORK/data/calvin/task_D_D \
        --output     $CALVIN_WORK/data/calvin_probe/rdvla_epoch0_adv_probe.json \
        --n_samples  300 --sigmas 0.05 0.1 0.2
"""

import argparse
import importlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",   required=True)
    p.add_argument("--data_root",    required=True)
    p.add_argument("--output",       required=True)
    p.add_argument("--model_id",     type=str,   default="openvla/openvla-7b")
    p.add_argument("--n_samples",    type=int,   default=300)
    p.add_argument("--sigmas",       type=float, nargs="+", default=[0.05, 0.1, 0.2])
    p.add_argument("--k_iters",      type=int,   default=None,
                   help="GRU iterations; if None, read from checkpoint training_state.pt")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--image_size",   type=int,   default=224)
    p.add_argument("--split",        type=str,   default="training")
    return p.parse_args()


# ── Recurrent action core (must match finetune_rdvla_calvin.py definition) ────

class RecurrentActionCore(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int = 7, k_iters: int = 8):
        super().__init__()
        self.k_iters = k_iters
        self.gru = nn.GRUCell(action_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, action_dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        B, D = hidden.shape
        h = hidden
        a = torch.zeros(B, 7, device=hidden.device, dtype=hidden.dtype)
        for _ in range(self.k_iters):
            h = self.gru(a, h)
            a = self.output_proj(h)
        return a


# ── Image helpers ─────────────────────────────────────────────────────────────

_PRISMATIC_MEAN = torch.tensor([0.481, 0.457, 0.408]).view(3, 1, 1)
_PRISMATIC_STD  = torch.tensor([0.268, 0.261, 0.275]).view(3, 1, 1)


def to_normalised_tensor(rgb_np: np.ndarray, size: int) -> torch.Tensor:
    """uint8 HWC -> Prismatic-normalised CHW float32, matching RD-VLA training."""
    from PIL import Image as PILImage
    img = PILImage.fromarray(rgb_np).resize((size, size), PILImage.BILINEAR)
    t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    return (t - _PRISMATIC_MEAN) / _PRISMATIC_STD


def add_gaussian_noise(t: torch.Tensor, sigma: float, rng: torch.Generator) -> torch.Tensor:
    noise = torch.empty_like(t).normal_(generator=rng)
    return t + sigma * noise  # no clamp: noise in normalised space can exceed [0,1]


# ── Language annotation loader ────────────────────────────────────────────────

def build_episode_lang_map(data_root: Path, split: str) -> dict:
    ann_path = data_root / split / "lang_annotations" / "auto_lang_ann.npy"
    if not ann_path.exists():
        return {}
    ann = np.load(str(ann_path), allow_pickle=True).item()
    lang_ann   = ann["language"]["ann"]
    indx_pairs = ann["info"]["indx"]
    ep_to_lang = {}
    for i, (start_id, end_id) in enumerate(indx_pairs):
        lang_str = str(lang_ann[i]) if i < len(lang_ann) else "pick up the block"
        for ep_id in range(start_id, end_id + 1):
            ep_to_lang[ep_id] = lang_str
    return ep_to_lang


def episode_id_from_path(ep_path: Path) -> int:
    try:
        return int(ep_path.stem.replace("episode_", ""))
    except ValueError:
        return -1


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    data_root  = Path(args.data_root)

    print(f"[probe] checkpoint={ckpt_path}", flush=True)
    print(f"[probe] device={device}  n_samples={args.n_samples}  "
          f"sigmas={args.sigmas}", flush=True)

    # ── Determine k_iters ─────────────────────────────────────────────────────
    k_iters = args.k_iters
    if k_iters is None:
        state_path = ckpt_path / "training_state.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            k_iters = state.get("meta", {}).get("k_iters", 8)
        else:
            k_iters = 8
    print(f"[probe] k_iters={k_iters}", flush=True)

    # ── Load model via importlib (mirrors finetune_rdvla_calvin.py) ───────────
    from transformers import AutoProcessor
    from peft import PeftModel

    cache_dir = os.environ.get("HF_HOME", None)
    _hf_modules = os.path.join(
        cache_dir or os.path.expanduser("~/.cache/huggingface"), "modules"
    )
    if _hf_modules not in sys.path:
        sys.path.insert(0, _hf_modules)

    print(f"[probe] Loading processor from {args.model_id} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        args.model_id, cache_dir=cache_dir, trust_remote_code=True
    )

    _mdl_mod = importlib.import_module(
        "transformers_modules.openvla.openvla_hyphen_7b"
        ".47a0ec7fc4ec123775a391911046cf33cf9ed83f.modeling_prismatic"
    )
    OpenVLAForActionPrediction = _mdl_mod.OpenVLAForActionPrediction

    print(f"[probe] Loading base model {args.model_id} ...", flush=True)
    model = OpenVLAForActionPrediction.from_pretrained(
        args.model_id, cache_dir=cache_dir, dtype=torch.bfloat16,
    )
    print(f"[probe] Applying LoRA adapter from {ckpt_path} ...", flush=True)
    model = PeftModel.from_pretrained(model, str(ckpt_path), is_trainable=False)
    model = model.to(device)
    model.eval()

    try:
        D = model.config.text_config.hidden_size
    except AttributeError:
        D = getattr(model.config, "hidden_size", 4096)

    # ── Load recurrent core ───────────────────────────────────────────────────
    rec_core = RecurrentActionCore(hidden_dim=D, action_dim=7, k_iters=k_iters)
    rec_core = rec_core.to(device, dtype=torch.bfloat16)

    core_path = ckpt_path / "rec_core.pt"
    if core_path.exists():
        rec_core.load_state_dict(
            torch.load(core_path, map_location=device, weights_only=True)
        )
        print(f"[probe] Loaded rec_core from {core_path}", flush=True)
        needs_warmup = False
    else:
        print(f"[probe] rec_core.pt not found — cannot proceed without trained "
              f"recurrent core. Check checkpoint path.", flush=True)
        sys.exit(1)
    rec_core.eval()

    # ── Load episodes ─────────────────────────────────────────────────────────
    ep_dir = data_root / args.split
    all_episodes = sorted(ep_dir.glob("episode_*.npz"))
    print(f"[probe] {len(all_episodes)} episodes found", flush=True)

    ep_to_lang = build_episode_lang_map(data_root, args.split)
    print(f"[probe] Language map: {len(ep_to_lang)} episode-lang pairs", flush=True)

    rng_sample = random.Random(args.seed)
    selected = rng_sample.sample(all_episodes, min(args.n_samples, len(all_episodes)))

    # ── Probe ─────────────────────────────────────────────────────────────────
    torch_rng = torch.Generator(device="cpu")  # normalised tensors are CPU before .to(device)
    torch_rng.manual_seed(args.seed)

    results_per_sigma = {s: {"ras": [], "rs": []} for s in args.sigmas}

    for i, ep_path in enumerate(selected):
        data = np.load(str(ep_path), allow_pickle=True)
        ep_id = episode_id_from_path(ep_path)
        lang  = ep_to_lang.get(ep_id,
                str(data.get("language_ann", ["pick up the block"])[0]))

        static_t  = to_normalised_tensor(data["rgb_static"], args.image_size)
        gripper_t = to_normalised_tensor(
            data.get("rgb_gripper", data["rgb_static"]), args.image_size
        )

        enc = processor.tokenizer(
            lang, return_tensors="pt",
            padding="max_length", truncation=True, max_length=32
        )
        iids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)

        # Clean inference
        pv_clean = torch.cat([static_t, gripper_t], dim=0).unsqueeze(0).to(
            device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            with autocast(dtype=torch.bfloat16):
                out_clean = model(pixel_values=pv_clean, input_ids=iids,
                                  attention_mask=attn, output_hidden_states=True)
                h_clean = out_clean.hidden_states[-1][:, -1, :]
                a_clean = rec_core(h_clean)

        a_clean_np = a_clean.float().cpu().numpy().squeeze(0)
        h_clean_np = h_clean.float().cpu().numpy().squeeze(0)

        # Noisy inference: perturb static channel in normalised space
        for sigma in args.sigmas:
            static_noisy = add_gaussian_noise(static_t, sigma, torch_rng)
            pv_noisy = torch.cat([static_noisy, gripper_t], dim=0).unsqueeze(0).to(
                device, dtype=torch.bfloat16
            )
            with torch.no_grad():
                with autocast(dtype=torch.bfloat16):
                    out_noisy = model(pixel_values=pv_noisy, input_ids=iids,
                                      attention_mask=attn, output_hidden_states=True)
                    h_noisy = out_noisy.hidden_states[-1][:, -1, :]
                    a_noisy = rec_core(h_noisy)

            a_noisy_np = a_noisy.float().cpu().numpy().squeeze(0)
            h_noisy_np = h_noisy.float().cpu().numpy().squeeze(0)

            ras = (np.linalg.norm(a_noisy_np - a_clean_np) /
                   (np.linalg.norm(a_clean_np) + 1e-6))
            rs  = (np.linalg.norm(h_noisy_np - h_clean_np) /
                   (np.linalg.norm(h_clean_np) + 1e-6))

            results_per_sigma[sigma]["ras"].append(float(ras))
            results_per_sigma[sigma]["rs"].append(float(rs))

        if (i + 1) % 50 == 0:
            for s in args.sigmas:
                ras_vals = results_per_sigma[s]["ras"]
                print(f"[probe] {i+1}/{len(selected)}  σ={s:.2f}  "
                      f"mean_RAS={np.mean(ras_vals):.4f}", flush=True)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    summary = {}
    for sigma in args.sigmas:
        ras_vals = np.array(results_per_sigma[sigma]["ras"])
        rs_vals  = np.array(results_per_sigma[sigma]["rs"])
        summary[f"sigma_{sigma:.2f}"] = {
            "mean_RAS":   float(np.mean(ras_vals)),
            "median_RAS": float(np.median(ras_vals)),
            "p95_RAS":    float(np.percentile(ras_vals, 95)),
            "std_RAS":    float(np.std(ras_vals)),
            "mean_RS":    float(np.mean(rs_vals)),
            "median_RS":  float(np.median(rs_vals)),
        }
        print(f"[probe] σ={sigma:.2f}  "
              f"mean_RAS={summary[f'sigma_{sigma:.2f}']['mean_RAS']:.4f}  "
              f"mean_RS={summary[f'sigma_{sigma:.2f}']['mean_RS']:.4f}", flush=True)

    result = {
        "model":      "rdvla",
        "checkpoint": str(ckpt_path),
        "k_iters":    k_iters,
        "n_samples":  len(selected),
        "sigmas":     args.sigmas,
        "rec_core_from_checkpoint": True,
        "summary":    summary,
    }

    os.makedirs(Path(args.output).parent, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[probe] Written to {args.output}", flush=True)

    print("\n=== ADVERSARIAL PROBE SUMMARY ===", flush=True)
    print(f"Checkpoint: {ckpt_path}  k_iters={k_iters}", flush=True)
    print(f"n_samples: {len(selected)}", flush=True)
    print(f"{'sigma':<8} {'mean_RAS':>10} {'p95_RAS':>10} {'mean_RS':>10}", flush=True)
    for sigma in args.sigmas:
        s = summary[f"sigma_{sigma:.2f}"]
        print(f"{sigma:<8.2f} {s['mean_RAS']:>10.4f} {s['p95_RAS']:>10.4f} "
              f"{s['mean_RS']:>10.4f}", flush=True)
    print("=================================", flush=True)


if __name__ == "__main__":
    main()
