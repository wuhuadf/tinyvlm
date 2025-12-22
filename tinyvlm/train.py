"""Training loop for pretrain and finetune stages."""
import math
import time
from pathlib import Path

import torch
import torch.nn as nn


def cosine_with_warmup(step, warmup_steps, max_steps, lr, min_lr=0.0):
    if step < warmup_steps:
        return lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * progress))


class Trainer:
    def __init__(self, model, loader, cfg, device="cuda", out_dir="runs/default"):
        self.model = model.to(device)
        self.loader = loader
        self.cfg = cfg
        self.device = device
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg["optim"]["lr"],
            weight_decay=cfg["optim"]["weight_decay"],
            betas=tuple(cfg["optim"]["betas"]),
        )
        self.dtype = {"float32": torch.float32,
                      "float16": torch.float16,
                      "bfloat16": torch.bfloat16}[cfg["train"]["dtype"]]

    def step(self, batch, step):
        images = batch["images"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)

        lr = cosine_with_warmup(
            step,
            self.cfg["optim"]["warmup_steps"],
            self.cfg["train"]["max_steps"],
            self.cfg["optim"]["lr"],
        )
        for g in self.opt.param_groups:
            g["lr"] = lr

        with torch.amp.autocast("cuda", dtype=self.dtype):
            out = self.model(images, input_ids, labels=labels)
            loss = out["loss"]
        if not torch.isfinite(loss):
            # skip the step rather than NaN the whole run
            self.opt.zero_grad(set_to_none=True)
            return {"loss": float("nan"), "lr": lr, "skipped": True}
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(),
                                 self.cfg["train"]["grad_clip"])
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return {"loss": loss.item(), "lr": lr}

    def fit(self):
        self.model.train()
        max_steps = self.cfg["train"]["max_steps"]
        log_every = self.cfg["train"]["log_every"]
        ckpt_every = self.cfg["train"]["ckpt_every"]

        step = 0
        t0 = time.time()
        loss_sum = 0.0
        skipped = 0

        while step < max_steps:
            for batch in self.loader:
                metrics = self.step(batch, step)
                if metrics.get("skipped"):
                    skipped += 1
                else:
                    loss_sum += metrics["loss"]
                if step % log_every == 0 and step > 0:
                    avg = loss_sum / max(1, log_every - skipped)
                    ips = log_every / max(1e-9, time.time() - t0)
                    extra = f"  skipped {skipped}" if skipped else ""
                    print(f"step {step:6d}  loss {avg:.4f}  lr {metrics['lr']:.2e}  iter/s {ips:.2f}{extra}")
                    loss_sum = 0.0
                    skipped = 0
                    t0 = time.time()
                if step % ckpt_every == 0 and step > 0:
                    self.save(step)
                step += 1
                if step >= max_steps:
                    break
        self.save(step, final=True)

    def save(self, step, final=False):
        name = "final.pt" if final else f"step-{step:06d}.pt"
        path = self.out_dir / name
        torch.save({
            "step": step,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
        }, path)
        print(f"[ckpt] saved {path}")
