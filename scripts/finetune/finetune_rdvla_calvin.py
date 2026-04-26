"""
Fine-tune RD-VLA on CALVIN task_D_D.

Architecture: Prismatic backbone + 12-iteration recurrent action core (K=12).
Memory: K=12 unrolling over 7B backbone requires 80 GB VRAM (H100).
        Fallback: K=8 + gradient checkpointing on A100 40 GB.

Usage:
    python finetune_rdvla_calvin.py \
        --resume_if_exists \
        --ckpt_dir $CALVIN_WORK/ckpts/rdvla \
        --data_root $CALVIN_WORK/data/calvin/task_D_D \
        --log_dir $CALVIN_WORK/logs/calvin_finetune \
        [--k_iters 8]   # reduce from 12 on A100 to avoid OOM
"""

import argparse
import os
import signal
import sys
import time
import json
import random
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import wandb
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler, autocast


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--resume_if_exists", action="store_true")
    p.add_argument("--ckpt_dir", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--log_dir", type=str, required=True)
    p.add_argument("--model_id", type=str, default="openvla/openvla-7b",
                   help="Prismatic backbone; substitute with RD-VLA HF ID when known")
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--per_gpu_batch", type=int, default=2,
                   help="Use 4 on H100, 2 on A100 with K=8")
    p.add_argument("--grad_accum", type=int, default=16,
                   help="Effective batch = per_gpu_batch * grad_accum = 32")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--k_iters", type=int, default=12,
                   help="Recurrent unroll depth. Use 8 as fallback on A100.")
    p.add_argument("--ckpt_interval_sec", type=int, default=600)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    p.add_argument("--wandb_project", type=str, default="calvin-finetune")
    p.add_argument("--wandb_run_name", type=str, default="rdvla")
    p.add_argument("--wandb_offline", action="store_true",
                   help="Log offline (useful if compute node has no internet)")
    return p.parse_args()


# ── Recurrent action core ─────────────────────────────────────────────────────
class RecurrentActionCore(nn.Module):
    """
    K-step recurrent core over a frozen (or LoRA-adapted) backbone hidden state.
    Mimics RD-VLA's recurrent action head:
      h_0 = backbone_hidden
      h_k = GRU(h_{k-1}, action_k-1)
      action_K = output_proj(h_K)
    """

    def __init__(self, hidden_dim: int, action_dim: int = 7, k_iters: int = 12):
        super().__init__()
        self.k_iters = k_iters
        self.gru = nn.GRUCell(action_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, action_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        hidden: (B, D)
        returns: (B, 7) predicted action after K recurrent steps
        """
        B, D = hidden.shape
        h = hidden
        a = torch.zeros(B, 7, device=hidden.device, dtype=hidden.dtype)
        for _ in range(self.k_iters):
            h = self.gru(a, h)
            a = self.output_proj(h)
        return a


# ── CALVIN dataset ────────────────────────────────────────────────────────────
class CalvinRDDataset(Dataset):
    def __init__(self, data_root: str, processor, image_size: int = 224,
                 split: str = "training"):
        self.root = Path(data_root) / split
        self.processor = processor
        self.image_size = image_size
        self.episodes = sorted(self.root.glob("episode_*.npz"))
        if not self.episodes:
            raise FileNotFoundError(f"No episodes in {self.root}")

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        data = np.load(self.episodes[idx], allow_pickle=True)
        rgb = data["rgb_static"]
        rgb_gripper = data["rgb_gripper"]
        lang = str(data.get("language_ann", ["pick up the block"])[0])
        action = data["actions"].astype(np.float32)

        from PIL import Image
        img = Image.fromarray(rgb).resize((self.image_size, self.image_size), Image.BILINEAR)
        img_gripper = Image.fromarray(rgb_gripper).resize((self.image_size, self.image_size), Image.BILINEAR)

        enc = self.processor.tokenizer(lang, return_tensors="pt",
                                       padding="max_length", truncation=True, max_length=32)

        def _to_tensor(pil_img):
            t = torch.from_numpy(np.array(pil_img)).permute(2, 0, 1).float() / 255.0
            mean = torch.tensor([0.481, 0.457, 0.408]).view(3, 1, 1)
            std  = torch.tensor([0.268, 0.261, 0.275]).view(3, 1, 1)
            return (t - mean) / std

        # Prismatic fused backbone expects 6-channel input (static + gripper stacked)
        img_tensor = torch.cat([_to_tensor(img), _to_tensor(img_gripper)], dim=0)

        return {
            "pixel_values": img_tensor,
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "action": torch.from_numpy(action),
        }


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def save_checkpoint(ckpt_dir, step, epoch, model, rec_core, optimizer,
                    scheduler, scaler, rng_state, meta, wandb_run_id=None):
    step_dir = Path(ckpt_dir) / f"step{step}"
    step_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(step_dir)
    torch.save(rec_core.state_dict(), step_dir / "rec_core.pt")
    torch.save({
        "step": step,
        "epoch": epoch,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict(),
        "rng": rng_state,
        "meta": meta,
        "wandb_run_id": wandb_run_id,
    }, step_dir / "training_state.pt")
    best_link = Path(ckpt_dir) / "best"
    if best_link.is_symlink():
        best_link.unlink()
    best_link.symlink_to(step_dir.resolve())
    print(f"[ckpt] saved step={step} at {step_dir}", flush=True)
    import shutil
    valid = sorted(int(d.name.replace("step", "")) for d in Path(ckpt_dir).glob("step*")
                   if (d / "training_state.pt").exists())
    for old in valid[:-3]:
        shutil.rmtree(Path(ckpt_dir) / f"step{old}", ignore_errors=True)


def find_latest_checkpoint(ckpt_dir):
    ckpt_path = Path(ckpt_dir)
    steps = []
    for d in ckpt_path.glob("step*"):
        if (d / "training_state.pt").exists():
            try:
                steps.append(int(d.name.replace("step", "")))
            except ValueError:
                pass
    if not steps:
        return None, 0, 0, None
    latest = max(steps)
    state = torch.load(ckpt_path / f"step{latest}" / "training_state.pt", map_location="cpu",
                       weights_only=False)
    return str(ckpt_path / f"step{latest}"), state["step"], state["epoch"], \
           state.get("wandb_run_id")


STOP_REQUESTED = False

def handle_sigterm(signum, frame):
    global STOP_REQUESTED
    print("[SIGTERM] Preemption — will checkpoint and exit.", flush=True)
    STOP_REQUESTED = True


def main():
    global STOP_REQUESTED
    args = parse_args()
    signal.signal(signal.SIGTERM, handle_sigterm)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_vram = torch.cuda.get_device_properties(0).total_memory // (1024**3) \
               if torch.cuda.is_available() else 0
    print(f"[init] device={device} gpu={gpu_name} vram={gpu_vram}GB k_iters={args.k_iters}",
          flush=True)

    # Auto-reduce K on A100 (40 GB) if user forgot
    if gpu_vram <= 42 and args.k_iters > 8:
        print(f"[warn] A100 detected with K={args.k_iters}; auto-reducing to K=8", flush=True)
        args.k_iters = 8

    import importlib
    from transformers import AutoProcessor
    from peft import LoraConfig, get_peft_model, TaskType

    cache_dir = os.environ.get("HF_HOME", None)
    resume_path, start_step, start_epoch, wandb_run_id = (None, 0, 0, None)

    if args.resume_if_exists:
        resume_path, start_step, start_epoch, wandb_run_id = \
            find_latest_checkpoint(args.ckpt_dir)

    if args.wandb_offline:
        os.environ["WANDB_MODE"] = "offline"
    run = wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        id=wandb_run_id,
        resume="allow",
        config=vars(args),
    )
    wandb_run_id = run.id

    print(f"[model] loading backbone {args.model_id} ...", flush=True)
    # Load processor first — this adds HF_HOME/modules to sys.path via trust_remote_code
    processor = AutoProcessor.from_pretrained(
        args.model_id, cache_dir=cache_dir, trust_remote_code=True
    )

    # AutoModelForVision2Seq is absent in this transformers build; load the class directly
    _hf_modules = os.path.join(cache_dir or os.path.expanduser("~/.cache/huggingface"), "modules")
    if _hf_modules not in sys.path:
        sys.path.insert(0, _hf_modules)
    _cfg_mod = importlib.import_module(
        "transformers_modules.openvla.openvla_hyphen_7b"
        ".47a0ec7fc4ec123775a391911046cf33cf9ed83f.configuration_prismatic"
    )
    _mdl_mod = importlib.import_module(
        "transformers_modules.openvla.openvla_hyphen_7b"
        ".47a0ec7fc4ec123775a391911046cf33cf9ed83f.modeling_prismatic"
    )
    OpenVLAForActionPrediction = _mdl_mod.OpenVLAForActionPrediction

    if resume_path:
        model = OpenVLAForActionPrediction.from_pretrained(
            args.model_id, cache_dir=cache_dir, dtype=torch.bfloat16,
        )
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resume_path, is_trainable=True)
    else:
        model = OpenVLAForActionPrediction.from_pretrained(
            args.model_id, cache_dir=cache_dir, dtype=torch.bfloat16,
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj", "k_proj", "out_proj",
                             "fc1", "fc2"],
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)

    model.gradient_checkpointing_enable()
    model = model.to(device)
    model.print_trainable_parameters()

    # Infer backbone hidden dim
    try:
        D = model.config.text_config.hidden_size
    except AttributeError:
        try:
            D = model.config.hidden_size
        except AttributeError:
            D = 4096  # openvla-7b default

    rec_core = RecurrentActionCore(hidden_dim=D, action_dim=7, k_iters=args.k_iters)
    rec_core = rec_core.to(device, dtype=torch.bfloat16)

    if resume_path and (Path(resume_path) / "rec_core.pt").exists():
        rec_core.load_state_dict(
            torch.load(Path(resume_path) / "rec_core.pt", map_location=device)
        )

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = CalvinRDDataset(args.data_root, processor, image_size=args.image_size)
    loader = DataLoader(dataset, batch_size=args.per_gpu_batch, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True,
                        persistent_workers=(args.num_workers > 0))
    print(f"[data] {len(dataset)} episodes", flush=True)

    # ── Optimizer ─────────────────────────────────────────────────────────────
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    total_steps = (len(loader) // args.grad_accum) * args.epochs
    all_params = list(filter(lambda p: p.requires_grad, model.parameters())) \
                 + list(rec_core.parameters())
    optimizer = AdamW(all_params, lr=args.lr, betas=(0.9, 0.95))
    warmup = LinearLR(optimizer, start_factor=1e-3, total_iters=args.warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine],
                              milestones=[args.warmup_steps])
    scaler = GradScaler(enabled=False)  # bf16 has fp32 exponent range; no loss scaling needed

    if resume_path:
        state = torch.load(Path(resume_path) / "training_state.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])

    meta = {"model_id": args.model_id, "k_iters": args.k_iters,
            "gpu": gpu_name, "vram_gb": gpu_vram}

    # ── Training ──────────────────────────────────────────────────────────────
    log_path = Path(args.log_dir) / "rdvla_train_log.jsonl"
    global_step = start_step
    last_ckpt_time = time.time()
    model.train()
    rec_core.train()
    optimizer.zero_grad()

    for epoch in range(start_epoch, args.epochs):
        if STOP_REQUESTED:
            break

        for batch_idx, batch in enumerate(loader):
            if STOP_REQUESTED:
                break

            pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            actions = batch["action"].to(device, dtype=torch.bfloat16)

            with autocast(dtype=torch.bfloat16):
                outputs = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                )
                last_hidden = outputs.hidden_states[-1][:, -1, :]  # (B, D)
                pred_actions = rec_core(last_hidden)
                loss = nn.functional.mse_loss(pred_actions, actions)

            scaler.scale(loss / args.grad_accum).backward()

            if (batch_idx + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                # Critical: clip gradient norm to prevent recurrent divergence
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(rec_core.parameters()),
                    args.grad_clip_norm,
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 50 == 0:
                    lr_now = optimizer.param_groups[0]["lr"]
                    loss_val = loss.item()
                    print(f"[train] e={epoch} step={global_step} loss={loss_val:.4f} "
                          f"lr={lr_now:.2e}", flush=True)
                    with open(log_path, "a") as f:
                        json.dump({"step": global_step, "epoch": epoch,
                                   "loss": loss_val, "lr": lr_now,
                                   "ts": datetime.utcnow().isoformat()}, f)
                        f.write("\n")
                    wandb.log({"train/loss": loss_val, "train/lr": lr_now,
                               "train/epoch": epoch}, step=global_step)

            if time.time() - last_ckpt_time >= args.ckpt_interval_sec:
                rng_state = {"torch": torch.get_rng_state(),
                             "numpy": np.random.get_state(),
                             "python": random.getstate()}
                save_checkpoint(args.ckpt_dir, global_step, epoch,
                                model, rec_core, optimizer, scheduler, scaler, rng_state, meta,
                                wandb_run_id=wandb_run_id)
                last_ckpt_time = time.time()

    rng_state = {"torch": torch.get_rng_state(),
                 "numpy": np.random.get_state(),
                 "python": random.getstate()}
    save_checkpoint(args.ckpt_dir, global_step, args.epochs,
                    model, rec_core, optimizer, scheduler, scaler, rng_state, meta,
                    wandb_run_id=wandb_run_id)

    if STOP_REQUESTED:
        print("[exit] Clean preempt exit.", flush=True)
        wandb.finish(exit_code=0)
        sys.exit(0)

    print("[done] RD-VLA fine-tuning complete.", flush=True)
    wandb.finish()


if __name__ == "__main__":
    main()
