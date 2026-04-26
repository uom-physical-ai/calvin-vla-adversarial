"""
Fine-tune DeepThinkVLA on CALVIN task_D_D.

Usage:
    python finetune_dt_calvin.py \
        --resume_if_exists \
        --ckpt_dir $CALVIN_WORK/ckpts/dt \
        --data_root $CALVIN_WORK/data/calvin/task_D_D \
        --log_dir $CALVIN_WORK/logs/calvin_finetune \
        [--cot_corpus $CALVIN_WORK/data/calvin_cot_corpus.jsonl]

Strategy for CoT:
  (a) If --cot_corpus is provided and the file exists, use synthetic CoT from that file.
  (b) Otherwise fall back to training without CoT (plain action supervision only).
      The CoT flag is recorded in training_state.pt for interpretability.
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
    p.add_argument("--cot_corpus", type=str, default=None,
                   help="Path to calvin_cot_corpus.jsonl (optional)")
    p.add_argument("--model_id", type=str, default="google/paligemma-3b-pt-224")
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--per_gpu_batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--action_bins", type=int, default=2048)
    p.add_argument("--ckpt_interval_sec", type=int, default=600)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--wandb_project", type=str, default="calvin-finetune")
    p.add_argument("--wandb_run_name", type=str, default="dt")
    p.add_argument("--wandb_offline", action="store_true",
                   help="Log offline (useful if compute node has no internet)")
    return p.parse_args()


# ── Action tokeniser (2048-bin uniform) ──────────────────────────────────────
class ActionTokenizer:
    """Discretises continuous [-1,1] actions into 2048 uniform bins."""

    def __init__(self, n_bins: int = 2048):
        self.n_bins = n_bins
        self.edges = np.linspace(-1.0, 1.0, n_bins + 1)

    def encode(self, action: np.ndarray) -> np.ndarray:
        return np.clip(np.digitize(action, self.edges) - 1, 0, self.n_bins - 1).astype(np.int64)

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        centres = (self.edges[:-1] + self.edges[1:]) / 2
        return centres[tokens].astype(np.float32)


# ── CALVIN dataset with optional CoT ─────────────────────────────────────────
class CalvinDTDataset(Dataset):
    def __init__(self, data_root: str, processor, action_tokenizer: ActionTokenizer,
                 cot_lookup: dict, image_size: int = 224, split: str = "training"):
        self.root = Path(data_root) / split
        self.processor = processor
        self.action_tok = action_tokenizer
        self.cot_lookup = cot_lookup  # {lang_key: cot_text}
        self.image_size = image_size
        self.episodes = sorted(self.root.glob("episode_*.npz"))
        if not self.episodes:
            raise FileNotFoundError(f"No episodes in {self.root}")

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        data = np.load(self.episodes[idx], allow_pickle=True)
        rgb_static = data["rgb_static"]
        lang = str(data.get("language_ann", ["pick up the block"])[0])
        action = data["actions"].astype(np.float32)

        from PIL import Image
        img = Image.fromarray(rgb_static).resize((self.image_size, self.image_size), Image.BILINEAR)

        cot = self.cot_lookup.get(lang, "")
        if cot:
            prompt = f"<image>Task: {lang}\nThought: {cot}\nAction:"
        else:
            prompt = f"<image>Task: {lang}\nAction:"

        action_tokens = self.action_tok.encode(action)  # (7,) int64

        # Build input via processor — max_length=384 to fit 256 image tokens + 128 text
        enc = self.processor(
            images=img,
            text=prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=384,
        )

        return {
            "pixel_values": enc["pixel_values"].squeeze(0),
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc["token_type_ids"].squeeze(0),
            "action_tokens": torch.from_numpy(action_tokens),
            "action_continuous": torch.from_numpy(action),
        }


def load_cot_lookup(cot_corpus_path: str) -> dict:
    lookup = {}
    if cot_corpus_path and Path(cot_corpus_path).exists():
        with open(cot_corpus_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    lookup[rec["lang"]] = rec["cot"]
                except Exception:
                    pass
        print(f"[cot] loaded {len(lookup)} entries from {cot_corpus_path}", flush=True)
    else:
        print("[cot] No corpus found — training without CoT (fallback b)", flush=True)
    return lookup


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def save_checkpoint(ckpt_dir, step, epoch, model, action_head, optimizer, scheduler, scaler,
                    rng_state, meta, wandb_run_id=None):
    step_dir = Path(ckpt_dir) / f"step{step}"
    step_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(step_dir)
    torch.save(action_head.state_dict(), step_dir / "action_head.pt")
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
    print("[SIGTERM] Preemption signal — will checkpoint and exit.", flush=True)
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
    print(f"[init] device={device}", flush=True)

    cot_lookup = load_cot_lookup(args.cot_corpus)
    using_cot = len(cot_lookup) > 0
    action_tok = ActionTokenizer(n_bins=args.action_bins)

    # ── Load model ────────────────────────────────────────────────────────────
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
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

    print(f"[model] loading {args.model_id} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        args.model_id, cache_dir=cache_dir
    )

    if resume_path:
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            args.model_id, cache_dir=cache_dir, torch_dtype=torch.bfloat16
        )
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resume_path, is_trainable=True)
    else:
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            args.model_id, cache_dir=cache_dir, torch_dtype=torch.bfloat16
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)

    model.gradient_checkpointing_enable()
    model = model.to(device)
    model.print_trainable_parameters()

    # Action head: maps last hidden state -> 7 continuous action dims
    D = model.config.text_config.hidden_size if hasattr(model.config, "text_config") \
        else model.config.hidden_size
    action_head = nn.Sequential(
        nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, 7)
    ).to(device, dtype=torch.bfloat16)

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = CalvinDTDataset(args.data_root, processor, action_tok, cot_lookup,
                               image_size=args.image_size)
    loader = DataLoader(dataset, batch_size=args.per_gpu_batch, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True,
                        persistent_workers=(args.num_workers > 0))
    print(f"[data] {len(dataset)} episodes, using_cot={using_cot}", flush=True)

    # ── Optimizer ─────────────────────────────────────────────────────────────
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    total_steps = (len(loader) // args.grad_accum) * args.epochs
    all_params = list(filter(lambda p: p.requires_grad, model.parameters())) \
                 + list(action_head.parameters())
    optimizer = AdamW(all_params, lr=args.lr, betas=(0.9, 0.95))
    warmup = LinearLR(optimizer, start_factor=1e-3, total_iters=args.warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine],
                              milestones=[args.warmup_steps])
    scaler = GradScaler(enabled=False)  # bf16 has fp32 exponent range; no loss scaling needed

    if resume_path:
        state = torch.load(Path(resume_path) / "training_state.pt", map_location=device,
                           weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        head_path = Path(resume_path) / "action_head.pt"
        if head_path.exists():
            action_head.load_state_dict(torch.load(head_path, map_location=device,
                                                   weights_only=True))
            print(f"[ckpt] restored action_head from {head_path}", flush=True)

    meta = {"model_id": args.model_id, "using_cot": using_cot, "action_bins": args.action_bins}

    # ── Training ──────────────────────────────────────────────────────────────
    log_path = Path(args.log_dir) / "dt_train_log.jsonl"
    global_step = start_step
    last_ckpt_time = time.time()
    model.train()
    action_head.train()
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
            token_type_ids = batch["token_type_ids"].to(device)
            actions = batch["action_continuous"].to(device, dtype=torch.bfloat16)

            with autocast(dtype=torch.bfloat16):
                outputs = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    token_type_ids=token_type_ids,
                    output_hidden_states=True,
                )
                last_hidden = outputs.hidden_states[-1][:, -1, :]
                pred_actions = action_head(last_hidden)
                loss = nn.functional.mse_loss(pred_actions, actions)

            scaler.scale(loss / args.grad_accum).backward()

            if (batch_idx + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(action_head.parameters()), 1.0)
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
                                model, action_head, optimizer, scheduler, scaler, rng_state, meta,
                                wandb_run_id=wandb_run_id)
                last_ckpt_time = time.time()

    rng_state = {"torch": torch.get_rng_state(),
                 "numpy": np.random.get_state(),
                 "python": random.getstate()}
    save_checkpoint(args.ckpt_dir, global_step, args.epochs,
                    model, action_head, optimizer, scheduler, scaler, rng_state, meta,
                    wandb_run_id=wandb_run_id)

    if STOP_REQUESTED:
        print("[exit] Clean preempt exit.", flush=True)
        wandb.finish(exit_code=0)
        sys.exit(0)

    print("[done] DT fine-tuning complete.", flush=True)
    wandb.finish()


if __name__ == "__main__":
    main()
