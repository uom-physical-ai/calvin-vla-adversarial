"""
Adversarial visual probe for OFT (OpenVLA-7B LoRA) checkpoint on CALVIN.

Same RAS/RS metrics as probe_adversarial_dt_calvin.py.

Key differences from DT probe:
  - Base model: openvla/openvla-7b (Prismatic, trust_remote_code=True)
  - LoRA adapter loaded via PeftModel
  - Input: 6-channel pixel_values = cat([static, gripper], dim=0), raw [0,1]
  - Language tokenised with processor.tokenizer (max_length=32), not full processor
  - Noise added to static channel (3ch) in [0,1] space before 6ch concat
  - Action head loaded from action_head.pt (Linear(D,256)->SiLU->Linear(256,7))

Usage:
    python probe_adversarial_oft_calvin.py \
        --checkpoint $CALVIN_WORK/ckpts/oft/best \
        --data_root  $CALVIN_WORK/data/calvin/task_D_D \
        --output     $CALVIN_WORK/data/calvin_probe/oft_epoch0_adv_probe.json \
        --n_samples  300 --sigmas 0.05 0.1 0.2
"""

import argparse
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
    p.add_argument("--warmup_steps", type=int,   default=500)
    p.add_argument("--warmup_batch", type=int,   default=16)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--image_size",   type=int,   default=224)
    p.add_argument("--split",        type=str,   default="training")
    return p.parse_args()


# ── Image helpers ─────────────────────────────────────────────────────────────

def to_tensor(rgb_np: np.ndarray, size: int) -> torch.Tensor:
    """uint8 HWC -> [0,1] CHW float32, matching OFT training preprocessing."""
    from PIL import Image as PILImage
    img = PILImage.fromarray(rgb_np).resize((size, size), PILImage.BILINEAR)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0


def add_gaussian_noise(t: torch.Tensor, sigma: float, rng: torch.Generator) -> torch.Tensor:
    noise = torch.empty_like(t).normal_(generator=rng)
    return (t + sigma * noise).clamp(0.0, 1.0)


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


# ── Action head warm-up (fallback if action_head.pt missing) ──────────────────

def train_action_head(model, action_head, episodes, ep_to_lang, tokenizer,
                      device, args) -> None:
    model.eval()
    action_head.train()
    optimizer = torch.optim.Adam(action_head.parameters(), lr=1e-3)
    rng = random.Random(args.seed)
    ep_list = list(episodes)

    step = 0
    total_loss = 0.0
    while step < args.warmup_steps:
        batch_idxs = rng.choices(range(len(ep_list)), k=args.warmup_batch)
        pv_list, act_list, texts = [], [], []
        for bi in batch_idxs:
            ep_path = ep_list[bi]
            data = np.load(str(ep_path), allow_pickle=True)
            ep_id = episode_id_from_path(ep_path)
            lang = ep_to_lang.get(ep_id,
                   str(data.get("language_ann", ["pick up the block"])[0]))
            static  = to_tensor(data["rgb_static"],  args.image_size)
            gripper = to_tensor(data.get("rgb_gripper", data["rgb_static"]),
                                args.image_size)
            pv_list.append(torch.cat([static, gripper], dim=0))
            act_list.append(torch.from_numpy(data["actions"].astype(np.float32)))
            texts.append(lang)

        pv = torch.stack(pv_list).to(device, dtype=torch.bfloat16)  # (B,6,H,W)
        enc = tokenizer(texts, return_tensors="pt", padding="max_length",
                        truncation=True, max_length=32)
        iids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        act_gt = torch.stack(act_list).to(device, dtype=torch.bfloat16)

        with torch.no_grad():
            with autocast(dtype=torch.bfloat16):
                outs = model(pixel_values=pv, input_ids=iids,
                             attention_mask=attn, output_hidden_states=True)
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

    # ── Load model ────────────────────────────────────────────────────────────
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from peft import PeftModel

    cache_dir = os.environ.get("HF_HOME", None)

    print(f"[probe] Loading processor from {args.model_id} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        args.model_id, cache_dir=cache_dir, trust_remote_code=True
    )

    print(f"[probe] Loading base model {args.model_id} ...", flush=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model_id, cache_dir=cache_dir, torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    print(f"[probe] Applying LoRA adapter from {ckpt_path} ...", flush=True)
    model = PeftModel.from_pretrained(model, str(ckpt_path), is_trainable=False)
    model = model.to(device)
    model.eval()

    try:
        D = model.config.text_config.hidden_size
    except AttributeError:
        D = getattr(model.config, "hidden_size", 4096)

    action_head = nn.Sequential(
        nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, 7)
    ).to(device, dtype=torch.bfloat16)

    head_path = ckpt_path / "action_head.pt"
    if head_path.exists():
        action_head.load_state_dict(
            torch.load(head_path, map_location=device, weights_only=True)
        )
        print(f"[probe] Loaded action_head from {head_path}", flush=True)
        needs_warmup = False
    else:
        print(f"[probe] action_head.pt not found — will train for "
              f"{args.warmup_steps} warmup steps", flush=True)
        needs_warmup = True

    # ── Load episodes ─────────────────────────────────────────────────────────
    ep_dir = data_root / args.split
    all_episodes = sorted(ep_dir.glob("episode_*.npz"))
    print(f"[probe] {len(all_episodes)} episodes found", flush=True)

    ep_to_lang = build_episode_lang_map(data_root, args.split)
    print(f"[probe] Language map: {len(ep_to_lang)} episode-lang pairs", flush=True)

    rng = random.Random(args.seed)
    selected = rng.sample(all_episodes, min(args.n_samples, len(all_episodes)))

    if needs_warmup:
        train_action_head(model, action_head, all_episodes, ep_to_lang,
                          processor.tokenizer, device, args)

    # ── Probe ─────────────────────────────────────────────────────────────────
    action_head.eval()
    model.eval()

    torch_rng = torch.Generator(device="cpu")  # img tensors are CPU before .to(device)
    torch_rng.manual_seed(args.seed)

    results_per_sigma = {s: {"ras": [], "rs": []} for s in args.sigmas}

    for i, ep_path in enumerate(selected):
        data = np.load(str(ep_path), allow_pickle=True)
        ep_id = episode_id_from_path(ep_path)
        lang  = ep_to_lang.get(ep_id,
                str(data.get("language_ann", ["pick up the block"])[0]))

        static_t  = to_tensor(data["rgb_static"], args.image_size)           # CPU [0,1] (3,H,W)
        gripper_t = to_tensor(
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
                a_clean = action_head(h_clean)

        a_clean_np = a_clean.float().cpu().numpy().squeeze(0)
        h_clean_np = h_clean.float().cpu().numpy().squeeze(0)

        # Noisy inference: perturb static image only (primary scene view)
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
        "model":      "oft",
        "checkpoint": str(ckpt_path),
        "n_samples":  len(selected),
        "sigmas":     args.sigmas,
        "action_head_trained_from_scratch": needs_warmup,
        "summary":    summary,
    }

    os.makedirs(Path(args.output).parent, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[probe] Written to {args.output}", flush=True)

    print("\n=== ADVERSARIAL PROBE SUMMARY ===", flush=True)
    print(f"Checkpoint: {ckpt_path}", flush=True)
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
