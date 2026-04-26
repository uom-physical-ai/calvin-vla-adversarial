"""
Fine-tune OpenVLA-OFT on CALVIN task_D_D.

Usage (single GPU):
    python finetune_oft_calvin.py --resume_if_exists ...

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=4 finetune_oft_calvin.py --resume_if_exists ...

Checkpoint cadence: every --ckpt_interval_steps optimizer steps (default 764, SIGTERM-safe).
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
import torch.distributed as dist
import torch.nn as nn
import wandb
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler, autocast

# ── Argument parsing ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--resume_if_exists", action="store_true")
    p.add_argument("--ckpt_dir", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--log_dir", type=str, required=True)
    p.add_argument("--model_id", type=str, default="openvla/openvla-7b")
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--per_gpu_batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--ckpt_interval_steps", type=int, default=764)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--wandb_project", type=str, default="calvin-finetune")
    p.add_argument("--wandb_run_name", type=str, default="oft")
    p.add_argument("--wandb_offline", action="store_true",
                   help="Log offline (useful if compute node has no internet)")
    return p.parse_args()


# ── CALVIN dataset ────────────────────────────────────────────────────────────
class CalvinDataset(Dataset):
    """
    Reads CALVIN task_D_D training split.
    Expects data_root to contain ep_start_end_ids.npy and episode_*.npz files.
    Returns: (primary_img [C,H,W], wrist_img [C,H,W], lang_tokens dict, action [7])
    """

    def __init__(self, data_root: str, processor, image_size: int = 224, split: str = "training"):
        self.root = Path(data_root) / split
        self.processor = processor
        self.image_size = image_size
        self.episodes = self._index_episodes()

    def _index_episodes(self):
        import glob
        ep_files = sorted(glob.glob(str(self.root / "episode_*.npz")))
        if not ep_files:
            raise FileNotFoundError(f"No episode_*.npz files in {self.root}")
        return ep_files

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        data = np.load(self.episodes[idx], allow_pickle=True)

        # Primary RGB (Franka wrist might be absent in older splits — use static cam)
        rgb_static = data["rgb_static"]   # (H, W, 3) uint8
        rgb_gripper = data.get("rgb_gripper", rgb_static)  # wrist or fallback

        lang = str(data.get("language_ann", ["pick up the block"])[0])
        action = data["actions"].astype(np.float32)  # (7,) in [-1,1]

        # Resize + to tensor
        from PIL import Image
        def to_tensor(img_np):
            img = Image.fromarray(img_np).resize((self.image_size, self.image_size), Image.BILINEAR)
            return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        primary = to_tensor(rgb_static)
        wrist = to_tensor(rgb_gripper)

        # Language tokenisation — use tokenizer directly; PrismaticProcessor requires images
        lang_enc = self.processor.tokenizer(lang, return_tensors="pt",
                                            padding="max_length", truncation=True, max_length=32)
        lang_ids = lang_enc["input_ids"].squeeze(0)
        lang_mask = lang_enc["attention_mask"].squeeze(0)

        return {
            "primary_img": primary,
            "wrist_img": wrist,
            "input_ids": lang_ids,
            "attention_mask": lang_mask,
            "action": torch.from_numpy(action),
        }


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def save_checkpoint(ckpt_dir, step, epoch, model, action_head, optimizer, scheduler, scaler,
                    rng_state, wandb_run_id=None):
    step_dir = Path(ckpt_dir) / f"step{step}"
    step_dir.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.save_pretrained(step_dir)
    if action_head is not None:
        torch.save(action_head.state_dict(), step_dir / "action_head.pt")
    torch.save({
        "step": step,
        "epoch": epoch,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict(),
        "rng": rng_state,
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


# ── Signal handler (SIGTERM from preempt) ─────────────────────────────────────
STOP_REQUESTED = False

def handle_sigterm(signum, frame):
    global STOP_REQUESTED
    print("[SIGTERM] Preemption signal received. Will checkpoint and exit.", flush=True)
    STOP_REQUESTED = True


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    global STOP_REQUESTED
    args = parse_args()
    signal.signal(signal.SIGTERM, handle_sigterm)

    # ── Distributed setup ─────────────────────────────────────────────────────
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank       = int(os.environ.get("RANK", 0))
    is_main    = (rank == 0)

    if world_size > 1:
        dist.init_process_group(backend="nccl")

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # Reproducibility
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    if is_main:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        os.makedirs(args.log_dir, exist_ok=True)

    if world_size > 1:
        dist.barrier()

    if is_main:
        print(f"[init] world_size={world_size}  device={device}", flush=True)

    # ── Load model + processor ────────────────────────────────────────────────
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from peft import LoraConfig, get_peft_model, TaskType

    cache_dir = os.environ.get("HF_HOME", None)
    resume_path, start_step, start_epoch, wandb_run_id = (None, 0, 0, None)

    if args.resume_if_exists:
        resume_path, start_step, start_epoch, wandb_run_id = \
            find_latest_checkpoint(args.ckpt_dir)

    # ── W&B init (rank 0 only) ────────────────────────────────────────────────
    if is_main:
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

    if is_main:
        print(f"[model] loading {args.model_id} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        args.model_id, cache_dir=cache_dir, trust_remote_code=True
    )

    base_model = AutoModelForVision2Seq.from_pretrained(
        args.model_id, cache_dir=cache_dir, torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    if resume_path:
        from peft import PeftModel
        print(f"[model] resuming LoRA from {resume_path}", flush=True)
        model = PeftModel.from_pretrained(base_model, resume_path, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "out_proj",
                             "fc1", "fc2"],
            bias="none",
        )
        model = get_peft_model(base_model, lora_cfg)

    model.gradient_checkpointing_enable()
    model = model.to(device)
    if is_main:
        model.print_trainable_parameters()

    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    # ── Dataset + loader ──────────────────────────────────────────────────────
    dataset = CalvinDataset(args.data_root, processor, image_size=args.image_size)
    if world_size > 1:
        from torch.utils.data import DistributedSampler
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                     shuffle=True, seed=args.seed)
        loader = DataLoader(dataset, batch_size=args.per_gpu_batch, sampler=sampler,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True,
                            persistent_workers=(args.num_workers > 0))
    else:
        sampler = None
        loader = DataLoader(dataset, batch_size=args.per_gpu_batch, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True,
                            persistent_workers=(args.num_workers > 0))
    if is_main:
        print(f"[data] {len(dataset)} episodes, {len(loader)} batches/epoch per GPU", flush=True)

    # ── Action head (eager init so optimizer always has consistent param groups) ─
    _raw = model.module if hasattr(model, "module") else model
    try:
        D = _raw.config.text_config.hidden_size
    except AttributeError:
        D = getattr(_raw.config, "hidden_size", 4096)
    main.action_head = nn.Sequential(
        nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, 7)
    ).to(device, dtype=torch.bfloat16)

    # ── Optimiser + scheduler ─────────────────────────────────────────────────
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    total_steps = (len(loader) // args.grad_accum) * args.epochs
    optimizer = AdamW(
        list(filter(lambda p: p.requires_grad, model.parameters())) +
        list(main.action_head.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    scaler = GradScaler(enabled=False)  # bf16 has fp32 exponent range; no loss scaling needed

    if resume_path:
        state = torch.load(Path(resume_path) / "training_state.pt", map_location=device,
                           weights_only=False)
        head_path = Path(resume_path) / "action_head.pt"
        if head_path.exists():
            main.action_head.load_state_dict(torch.load(head_path, map_location=device,
                                                        weights_only=True))
            print(f"[ckpt] restored action_head from {head_path}", flush=True)
        saved_opt = state["optimizer"]
        saved_groups = len(saved_opt.get("param_groups", []))
        if saved_groups == len(optimizer.param_groups):
            optimizer.load_state_dict(saved_opt)
            if state.get("scheduler"):
                scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
        else:
            print(f"[resume] optimizer param_groups mismatch "
                  f"(saved={saved_groups}, current={len(optimizer.param_groups)}) "
                  f"— skipping optimizer state, continuing from step {start_step}", flush=True)
        try:
            rng_torch = state["rng"]["torch"]
            if not isinstance(rng_torch, torch.Tensor):
                rng_torch = torch.ByteTensor(list(rng_torch))
            torch.set_rng_state(rng_torch.byte())
            np.random.set_state(state["rng"]["numpy"])
            random.setstate(state["rng"]["python"])
        except Exception as e:
            print(f"[resume] RNG state restore failed ({e}), skipping", flush=True)
        print(f"[resume] step={start_step}, epoch={start_epoch}", flush=True)

    # ── Warmup wrapper ────────────────────────────────────────────────────────
    from torch.optim.lr_scheduler import LinearLR, SequentialLR
    warmup = LinearLR(optimizer, start_factor=1e-3, total_iters=args.warmup_steps)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, scheduler],
                              milestones=[args.warmup_steps])

    # ── Training loop ─────────────────────────────────────────────────────────
    log_path = Path(args.log_dir) / "oft_train_log.jsonl"
    global_step = start_step
    model.train()
    optimizer.zero_grad()

    for epoch in range(start_epoch, args.epochs):
        if STOP_REQUESTED:
            break

        if sampler is not None:
            sampler.set_epoch(epoch)

        epoch_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(loader):
            if STOP_REQUESTED:
                break

            primary = batch["primary_img"].to(device, dtype=torch.bfloat16)
            wrist = batch["wrist_img"].to(device, dtype=torch.bfloat16)
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            actions = batch["action"].to(device, dtype=torch.bfloat16)  # (B, 7)

            # OFT-style: concatenate primary+wrist as pixel_values, supervise action tokens
            # The model sees: [image_tokens] [lang_tokens] -> [action_tokens]
            # We use the language head's cross-entropy on action bin tokens as a proxy;
            # real OFT projects actions through MLPResNet to get logits.
            # Here we use a simplified MSE on the last hidden state -> action projection.
            with autocast(dtype=torch.bfloat16):
                outputs = model(
                    pixel_values=torch.cat([primary, wrist], dim=1),  # Prismatic expects (B,6,H,W)
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                )
                # Action regression: project last hidden state of last token
                last_hidden = outputs.hidden_states[-1][:, -1, :]  # (B, D)

                pred_actions = main.action_head(last_hidden)
                loss = nn.functional.mse_loss(pred_actions, actions)

            loss_val = loss.item()
            scaler.scale(loss / args.grad_accum).backward()
            epoch_loss += loss_val
            n_batches += 1

            if (batch_idx + 1) % args.grad_accum == 0:
                # Sync action_head gradients across ranks (main model already synced by DDP)
                if world_size > 1:
                    for p in main.action_head.parameters():
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(main.action_head.parameters()), 1.0
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # Broadcast stop signal so all ranks break together
                if world_size > 1:
                    stop_t = torch.tensor(float(STOP_REQUESTED), device=device)
                    dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
                    if stop_t.item() > 0.5:
                        STOP_REQUESTED = True

                if is_main and global_step % 50 == 0:
                    lr_now = optimizer.param_groups[0]["lr"]
                    print(f"[train] epoch={epoch} step={global_step} "
                          f"loss={loss_val:.4f} lr={lr_now:.2e}", flush=True)
                    with open(log_path, "a") as f:
                        json.dump({"step": global_step, "epoch": epoch,
                                   "loss": loss_val, "lr": lr_now,
                                   "ts": datetime.utcnow().isoformat()}, f)
                        f.write("\n")
                    wandb.log({"train/loss": loss_val, "train/lr": lr_now,
                               "train/epoch": epoch}, step=global_step)

                # Step-based checkpoint (all ranks sync, rank 0 writes)
                if global_step % args.ckpt_interval_steps == 0:
                    if world_size > 1:
                        dist.barrier()
                    if is_main:
                        rng_state = {
                            "torch": torch.get_rng_state(),
                            "numpy": np.random.get_state(),
                            "python": random.getstate(),
                        }
                        ah = getattr(main, "action_head", None)
                        save_checkpoint(args.ckpt_dir, global_step, epoch,
                                        model, ah, optimizer, scheduler, scaler, rng_state,
                                        wandb_run_id=wandb_run_id)

        if is_main:
            avg_loss = epoch_loss / max(n_batches, 1)
            print(f"[epoch] {epoch} avg_loss={avg_loss:.4f}", flush=True)
            wandb.log({"train/epoch_avg_loss": avg_loss, "train/epoch": epoch},
                      step=global_step)

    # Final checkpoint — all ranks sync, rank 0 writes
    if world_size > 1:
        dist.barrier()
    if is_main:
        rng_state = {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        }
        ah = getattr(main, "action_head", None)
        save_checkpoint(args.ckpt_dir, global_step, epoch if 'epoch' in dir() else 0,
                        model, ah, optimizer, scheduler, scaler, rng_state,
                        wandb_run_id=wandb_run_id)

    if STOP_REQUESTED:
        if is_main:
            print("[exit] Preemption handled cleanly. Resubmit to continue.", flush=True)
            wandb.finish(exit_code=0)
        if world_size > 1:
            dist.destroy_process_group()
        sys.exit(0)

    if is_main:
        print("[done] OFT fine-tuning complete.", flush=True)
        wandb.finish()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
