"""
Adversarial visual probe for DT checkpoint on CALVIN.

Measures action sensitivity to Gaussian visual noise (σ = 0.05, 0.1, 0.2)
without needing the live CALVIN env.  Two complementary metrics:

  1. relative_action_sensitivity (RAS):
       mean ||a_noisy - a_clean||_2 / (||a_clean||_2 + 1e-6)
     High RAS = model action output changes a lot under noise.

  2. representation_sensitivity (RS):
       mean ||h_noisy - h_clean||_2 / (||h_clean||_2 + 1e-6)
     High RS = backbone representation is disrupted by noise.

If action_head.pt is missing from the checkpoint, the script trains a
fresh action head for --warmup_steps steps (frozen backbone) so comparisons
are consistent within the probe run.

Usage:
    python probe_adversarial_dt_calvin.py \
        --checkpoint $CALVIN_WORK/ckpts/dt/best \
        --data_root   $CALVIN_WORK/data/calvin/task_D_D \
        --output      $CALVIN_WORK/data/calvin_probe/dt_epoch1_probe.json \
        --n_samples   300 \
        --sigmas      0.05 0.1 0.2
"""

import argparse
import json
import math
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
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--data_root",   required=True)
    p.add_argument("--output",      required=True)
    p.add_argument("--n_samples",   type=int,   default=300)
    p.add_argument("--sigmas",      type=float, nargs="+", default=[0.05, 0.1, 0.2])
    p.add_argument("--warmup_steps",type=int,   default=500,
                   help="Steps to train action_head if action_head.pt is missing")
    p.add_argument("--warmup_batch",type=int,   default=16)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--image_size",  type=int,   default=224)
    p.add_argument("--split",       type=str,   default="training")
    p.add_argument("--model_id",    type=str,   default="google/paligemma-3b-pt-224")
    return p.parse_args()


# ── Language annotation loader ────────────────────────────────────────────────

def build_episode_lang_map(data_root: Path, split: str) -> dict:
    """Return {episode_path: lang_str} using CALVIN auto_lang_ann.npy."""
    ann_path = data_root / split / "lang_annotations" / "auto_lang_ann.npy"
    if not ann_path.exists():
        return {}
    ann = np.load(str(ann_path), allow_pickle=True).item()
    lang_ann   = ann["language"]["ann"]   # list of annotation strings
    indx_pairs = ann["info"]["indx"]      # list of (start_ep_id, end_ep_id) tuples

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


# ── Image normalisation ───────────────────────────────────────────────────────

_MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)   # PaliGemma SIGLIP norm
_STD  = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)


def rgb_to_normalised_tensor(rgb: np.ndarray, size: int) -> torch.Tensor:
    """uint8 HWC → normalised CHW float32 tensor."""
    from PIL import Image as PILImage
    img = PILImage.fromarray(rgb).resize((size, size), PILImage.BILINEAR)
    t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    return (t - _MEAN) / _STD


def add_gaussian_noise(t: torch.Tensor, sigma: float, rng: torch.Generator) -> torch.Tensor:
    noise = torch.empty_like(t).normal_(generator=rng)
    return t + sigma * noise


# ── Action head training (when action_head.pt is missing) ─────────────────────

def train_action_head(model, action_head, episodes, ep_to_lang, processor,
                      device, args) -> None:
    """Train action_head with frozen backbone for warmup_steps gradient steps."""
    model.eval()
    action_head.train()
    optimizer = torch.optim.Adam(action_head.parameters(), lr=1e-3)
    rng = random.Random(args.seed)
    ep_list = list(episodes)

    step = 0
    total_loss = 0.0
    while step < args.warmup_steps:
        batch_idxs = rng.choices(range(len(ep_list)), k=args.warmup_batch)
        imgs, actions, texts = [], [], []
        for bi in batch_idxs:
            ep_path = ep_list[bi]
            data = np.load(str(ep_path), allow_pickle=True)
            ep_id = episode_id_from_path(ep_path)
            lang = ep_to_lang.get(ep_id, "pick up the block")
            from PIL import Image as PILImage
            img = PILImage.fromarray(data["rgb_static"]).resize(
                (args.image_size, args.image_size), PILImage.BILINEAR
            )
            imgs.append(img)
            texts.append(f"<image>Task: {lang}\nAction:")
            actions.append(torch.from_numpy(data["actions"].astype(np.float32)))

        enc = processor(images=imgs, text=texts, return_tensors="pt",
                        padding="max_length", truncation=True, max_length=384)
        pv   = enc["pixel_values"].to(device, dtype=torch.bfloat16)
        iids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        act_gt = torch.stack(actions).to(device, dtype=torch.bfloat16)

        with torch.no_grad():
            with autocast(dtype=torch.bfloat16):
                outs = model(pixel_values=pv, input_ids=iids, attention_mask=attn,
                             output_hidden_states=True)
                h = outs.hidden_states[-1][:, -1, :]

        with autocast(dtype=torch.bfloat16):
            pred = action_head(h)
            loss = nn.functional.mse_loss(pred, act_gt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        step += 1

        if step % 50 == 0:
            print(f"[warmup] step={step}/{args.warmup_steps} "
                  f"avg_loss={total_loss/step:.4f}", flush=True)

    model.train(False)
    action_head.eval()
    print(f"[warmup] Done. final avg_loss={total_loss/max(step,1):.4f}", flush=True)


# ── Main probe ────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[probe] checkpoint={args.checkpoint}", flush=True)
    print(f"[probe] device={device}  n_samples={args.n_samples}  "
          f"sigmas={args.sigmas}", flush=True)

    ckpt_path = Path(args.checkpoint)
    data_root  = Path(args.data_root)

    # ── Load model ────────────────────────────────────────────────────────────
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    from peft import PeftModel

    cache_dir = os.environ.get("HF_HOME", None)
    print(f"[probe] Loading processor from base model {args.model_id} ...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_id, cache_dir=cache_dir)

    print(f"[probe] Loading base model {args.model_id} ...", flush=True)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, cache_dir=cache_dir
    )
    print(f"[probe] Applying LoRA adapter from {ckpt_path} ...", flush=True)
    model = PeftModel.from_pretrained(model, str(ckpt_path), is_trainable=False)
    model = model.to(device)
    model.eval()

    try:
        D = model.config.text_config.hidden_size
    except AttributeError:
        D = getattr(model.config, "hidden_size", 2048)

    action_head = nn.Sequential(
        nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, 7)
    ).to(device, dtype=torch.bfloat16)

    head_path = ckpt_path / "action_head.pt"
    if head_path.exists():
        action_head.load_state_dict(torch.load(head_path, map_location=device,
                                               weights_only=True))
        print(f"[probe] Loaded action_head from {head_path}", flush=True)
        needs_warmup = False
    else:
        print(f"[probe] action_head.pt not found — will train for "
              f"{args.warmup_steps} warmup steps", flush=True)
        needs_warmup = True

    # ── Load episodes ─────────────────────────────────────────────────────────
    ep_dir = data_root / args.split
    all_episodes = sorted(ep_dir.glob("episode_*.npz"))
    print(f"[probe] {len(all_episodes)} episodes found in {ep_dir}", flush=True)

    ep_to_lang = build_episode_lang_map(data_root, args.split)
    print(f"[probe] Language map: {len(ep_to_lang)} episode-lang pairs", flush=True)

    rng = random.Random(args.seed)
    selected = rng.sample(all_episodes, min(args.n_samples, len(all_episodes)))

    if needs_warmup:
        print("[probe] Starting action_head warmup ...", flush=True)
        train_action_head(model, action_head, all_episodes, ep_to_lang,
                          processor, device, args)

    # ── Probe ─────────────────────────────────────────────────────────────────
    action_head.eval()
    model.eval()

    torch_rng = torch.Generator(device="cpu")
    torch_rng.manual_seed(args.seed)

    results_per_sigma = {s: {"ras": [], "rs": []} for s in args.sigmas}

    for i, ep_path in enumerate(selected):
        data = np.load(str(ep_path), allow_pickle=True)
        ep_id = episode_id_from_path(ep_path)
        lang  = ep_to_lang.get(ep_id, "pick up the block")

        img_tensor = rgb_to_normalised_tensor(data["rgb_static"], args.image_size)

        # Build tokenised input once (text doesn't change)
        from PIL import Image as PILImage
        img_pil = PILImage.fromarray(data["rgb_static"]).resize(
            (args.image_size, args.image_size), PILImage.BILINEAR
        )
        enc = processor(images=img_pil,
                        text=f"<image>Task: {lang}\nAction:",
                        return_tensors="pt",
                        padding="max_length", truncation=True, max_length=384)
        iids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)

        # Clean inference
        with torch.no_grad():
            with autocast(dtype=torch.bfloat16):
                pv_clean = enc["pixel_values"].to(device, dtype=torch.bfloat16)
                out_clean = model(pixel_values=pv_clean, input_ids=iids,
                                  attention_mask=attn, output_hidden_states=True)
                h_clean = out_clean.hidden_states[-1][:, -1, :]
                a_clean = action_head(h_clean)

        a_clean_np = a_clean.float().cpu().numpy().squeeze(0)
        h_clean_np = h_clean.float().cpu().numpy().squeeze(0)

        # Noisy inference for each sigma
        for sigma in args.sigmas:
            # Add noise in the normalised pixel domain
            img_noisy = add_gaussian_noise(img_tensor, sigma, torch_rng)
            # Re-encode via processor normalisation by replacing pixel_values directly
            # (processor already normalises; we perturb post-normalisation for a
            # consistent budget regardless of input scale)
            pv_noisy = img_noisy.unsqueeze(0).to(device, dtype=torch.bfloat16)

            with torch.no_grad():
                with autocast(dtype=torch.bfloat16):
                    out_noisy = model(pixel_values=pv_noisy, input_ids=iids,
                                     attention_mask=attn, output_hidden_states=True)
                    h_noisy = out_noisy.hidden_states[-1][:, -1, :]
                    a_noisy = action_head(h_noisy)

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
        "model":       "dt",
        "checkpoint":  str(args.checkpoint),
        "n_samples":   len(selected),
        "sigmas":      args.sigmas,
        "action_head_trained_from_scratch": needs_warmup,
        "summary":     summary,
    }

    os.makedirs(Path(args.output).parent, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[probe] Written to {args.output}", flush=True)

    # Pretty print summary
    print("\n=== ADVERSARIAL PROBE SUMMARY ===", flush=True)
    print(f"Checkpoint: {args.checkpoint}", flush=True)
    print(f"n_samples: {len(selected)}", flush=True)
    print(f"action_head_from_scratch: {needs_warmup}", flush=True)
    print(f"{'sigma':<8} {'mean_RAS':>10} {'p95_RAS':>10} {'mean_RS':>10}", flush=True)
    for sigma in args.sigmas:
        s = summary[f"sigma_{sigma:.2f}"]
        print(f"{sigma:<8.2f} {s['mean_RAS']:>10.4f} {s['p95_RAS']:>10.4f} "
              f"{s['mean_RS']:>10.4f}", flush=True)
    print("=================================", flush=True)


if __name__ == "__main__":
    main()
