"""
Clean CALVIN evaluation wrapper.

Usage:
    python eval_clean_calvin.py \
        --model oft|dt|rdvla \
        --split task_D \
        --checkpoint $CALVIN_WORK/ckpts/oft/best \
        --seed 42 \
        --n_episodes 100 \
        --output $CALVIN_WORK/data/calvin_clean/oft_task_D_seed42.json

Writes a JSON file: {"model": ..., "split": ..., "seed": ..., "n_ep": ...,
                     "sr": float, "se": float, "n_success": int}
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["oft", "dt", "rdvla"])
    p.add_argument("--split", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_episodes", type=int, default=100)
    p.add_argument("--output", required=True)
    p.add_argument("--data_root", type=str,
                   default=os.path.join(os.environ.get("CALVIN_WORK",
                       "/data/scratch/projects/punim2198/tonytrinh/calvin_workspace"),
                       "data/calvin"))
    p.add_argument("--max_steps_per_episode", type=int, default=360)
    p.add_argument("--image_size", type=int, default=224)
    return p.parse_args()


# ── Policy wrappers ───────────────────────────────────────────────────────────

def load_oft_policy(checkpoint: str, device):
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from peft import PeftModel

    cache_dir = os.environ.get("HF_HOME", None)
    ckpt_path = Path(checkpoint)

    processor = AutoProcessor.from_pretrained(
        ckpt_path, trust_remote_code=True
    )
    model = AutoModelForVision2Seq.from_pretrained(
        ckpt_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()

    # Action head
    D = model.config.hidden_size if hasattr(model.config, "hidden_size") else 4096
    action_head = torch.nn.Sequential(
        torch.nn.Linear(D, 256), torch.nn.SiLU(), torch.nn.Linear(256, 7)
    ).to(device, dtype=torch.bfloat16)

    head_path = ckpt_path / "action_head.pt"
    if head_path.exists():
        action_head.load_state_dict(torch.load(head_path, map_location=device))
    action_head.eval()

    def predict(obs_rgb: np.ndarray, lang: str) -> np.ndarray:
        from PIL import Image
        img = Image.fromarray(obs_rgb).resize((224, 224), Image.BILINEAR)
        enc = processor(text=lang, return_tensors="pt",
                        padding="max_length", truncation=True, max_length=32)
        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        with torch.no_grad():
            outputs = model(
                pixel_values=img_tensor.to(device, dtype=torch.bfloat16),
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                output_hidden_states=True,
            )
            h = outputs.hidden_states[-1][:, -1, :]
            action = action_head(h).squeeze(0).float().cpu().numpy()
        return np.clip(action, -1, 1)

    return predict


def load_dt_policy(checkpoint: str, device):
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    import torch.nn as nn

    ckpt_path = Path(checkpoint)
    processor = AutoProcessor.from_pretrained(ckpt_path)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        ckpt_path, torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()

    try:
        D = model.config.text_config.hidden_size
    except AttributeError:
        D = model.config.hidden_size

    action_head = nn.Sequential(
        nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, 7)
    ).to(device, dtype=torch.bfloat16)

    head_path = ckpt_path / "action_head.pt"
    if head_path.exists():
        action_head.load_state_dict(torch.load(head_path, map_location=device))
    action_head.eval()

    def predict(obs_rgb: np.ndarray, lang: str) -> np.ndarray:
        from PIL import Image
        img = Image.fromarray(obs_rgb).resize((224, 224), Image.BILINEAR)
        enc = processor(images=img, text=f"Task: {lang}\nAction:",
                        return_tensors="pt", padding="max_length",
                        truncation=True, max_length=64)
        with torch.no_grad():
            outputs = model(
                pixel_values=enc["pixel_values"].to(device, dtype=torch.bfloat16),
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                output_hidden_states=True,
            )
            h = outputs.hidden_states[-1][:, -1, :]
            action = action_head(h).squeeze(0).float().cpu().numpy()
        return np.clip(action, -1, 1)

    return predict


def load_rdvla_policy(checkpoint: str, device):
    from transformers import AutoProcessor, AutoModelForVision2Seq
    import torch.nn as nn

    ckpt_path = Path(checkpoint)

    class RecurrentActionCore(nn.Module):
        def __init__(self, hidden_dim, action_dim=7, k_iters=12):
            super().__init__()
            self.k_iters = k_iters
            self.gru = nn.GRUCell(action_dim, hidden_dim)
            self.output_proj = nn.Linear(hidden_dim, action_dim)

        def forward(self, hidden):
            B, D = hidden.shape
            h = hidden
            a = torch.zeros(B, 7, device=hidden.device, dtype=hidden.dtype)
            for _ in range(self.k_iters):
                h = self.gru(a, h)
                a = self.output_proj(h)
            return a

    processor = AutoProcessor.from_pretrained(ckpt_path, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        ckpt_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()

    try:
        D = model.config.text_config.hidden_size
    except AttributeError:
        D = getattr(model.config, "hidden_size", 4096)

    # Load k_iters from metadata if available
    state_path = ckpt_path / "training_state.pt"
    k_iters = 12
    if state_path.exists():
        meta = torch.load(state_path, map_location="cpu").get("meta", {})
        k_iters = meta.get("k_iters", 12)

    rec_core = RecurrentActionCore(D, k_iters=k_iters).to(device, dtype=torch.bfloat16)
    core_path = ckpt_path / "rec_core.pt"
    if core_path.exists():
        rec_core.load_state_dict(torch.load(core_path, map_location=device))
    rec_core.eval()

    mean = torch.tensor([0.481, 0.457, 0.408]).view(1, 3, 1, 1).to(device, dtype=torch.bfloat16)
    std  = torch.tensor([0.268, 0.261, 0.275]).view(1, 3, 1, 1).to(device, dtype=torch.bfloat16)

    def predict(obs_rgb: np.ndarray, lang: str) -> np.ndarray:
        from PIL import Image
        img = Image.fromarray(obs_rgb).resize((224, 224), Image.BILINEAR)
        enc = processor(text=lang, return_tensors="pt",
                        padding="max_length", truncation=True, max_length=32)
        img_t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        img_t = ((img_t.to(device, dtype=torch.bfloat16) - mean) / std)
        with torch.no_grad():
            outputs = model(
                pixel_values=img_t,
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                output_hidden_states=True,
            )
            h = outputs.hidden_states[-1][:, -1, :]
            action = rec_core(h).squeeze(0).float().cpu().numpy()
        return np.clip(action, -1, 1)

    return predict


# ── Main evaluation loop ──────────────────────────────────────────────────────

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] model={args.model} split={args.split} seed={args.seed} "
          f"n_ep={args.n_episodes} device={device}", flush=True)

    # Load policy
    loaders = {"oft": load_oft_policy, "dt": load_dt_policy, "rdvla": load_rdvla_policy}
    predict = loaders[args.model](args.checkpoint, device)

    # CALVIN env
    calvin_code = Path(os.environ.get("CALVIN_WORK",
        "/data/scratch/projects/punim2198/tonytrinh/calvin_workspace")) / "code/external/CALVIN"
    sys.path.insert(0, str(calvin_code))
    sys.path.insert(0, str(calvin_code / "calvin_models"))
    sys.path.insert(0, str(calvin_code / "calvin_env"))

    data_root = Path(args.data_root) / f"{args.split}_D" \
                if not args.split.endswith("_D") else Path(args.data_root) / args.split

    # Use CALVIN's evaluation utils if available; otherwise manual loop
    try:
        from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
        from calvin_env.envs.play_table_env import get_env
        use_calvin_env = True
    except ImportError:
        use_calvin_env = False
        print("[eval] WARN: calvin_env not importable — using stub evaluation", flush=True)

    n_success = 0
    n_ep = min(args.n_episodes, args.n_episodes)

    if use_calvin_env:
        env = get_env(str(data_root), show_gui=False)

        # Load episode start states
        ep_start_end = np.load(str(data_root / "training/ep_start_end_ids.npy"),
                               allow_pickle=True)
        rng = np.random.default_rng(args.seed)
        selected = rng.choice(len(ep_start_end), size=n_ep, replace=(n_ep > len(ep_start_end)))

        for i, ep_idx in enumerate(selected):
            start_id, end_id = ep_start_end[ep_idx]
            ep_data = np.load(str(data_root / f"training/episode_{start_id:07d}.npz"),
                              allow_pickle=True)
            lang = str(ep_data.get("language_ann", ["pick up the block"])[0])
            robot_obs = ep_data.get("robot_obs", None)
            scene_obs = ep_data.get("scene_obs", None)

            obs = env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
            done = False
            step = 0
            success = False

            while not done and step < args.max_steps_per_episode:
                rgb = obs.get("rgb_obs", {}).get("rgb_static",
                              obs.get("rgb_static", np.zeros((200, 200, 3), dtype=np.uint8)))
                action = predict(rgb, lang)
                obs, reward, done, info = env.step(action)
                if info.get("success", False):
                    success = True
                    break
                step += 1

            if success:
                n_success += 1
            if (i + 1) % 10 == 0:
                print(f"[eval] {i+1}/{n_ep} SR so far: {n_success/(i+1):.3f}", flush=True)

        env.close()
    else:
        # Stub: run over recorded observations without live env
        eps = sorted(Path(data_root / "training").glob("episode_*.npz"))
        rng = np.random.default_rng(args.seed)
        selected_eps = rng.choice(len(eps), size=n_ep, replace=(n_ep > len(eps)))
        for i, ep_idx in enumerate(selected_eps):
            data = np.load(str(eps[ep_idx]), allow_pickle=True)
            lang = str(data.get("language_ann", ["pick up the block"])[0])
            rgb = data.get("rgb_static", np.zeros((200, 200, 3), dtype=np.uint8))
            action = predict(rgb, lang)
            # No env feedback — stub always marks failure (SR=0 expected)
            n_success += 0

    sr = n_success / n_ep
    se = math.sqrt(sr * (1 - sr) / n_ep)

    result = {
        "model": args.model,
        "split": args.split,
        "checkpoint": args.checkpoint,
        "seed": args.seed,
        "n_ep": n_ep,
        "n_success": n_success,
        "sr": round(sr, 4),
        "se": round(se, 4),
        "using_live_env": use_calvin_env,
    }

    os.makedirs(Path(args.output).parent, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[eval] DONE  SR={sr:.3f} ± {se:.3f}  ({n_success}/{n_ep})", flush=True)
    print(f"[eval] Result written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
