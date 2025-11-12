"""Instruction-tune a pretrained TinyVLM."""
import argparse
from functools import partial

import torch
import yaml
from torch.utils.data import DataLoader

from tinyvlm.instruct_dataset import InstructDataset, collate_instruct
from tinyvlm.model import TinyVLM
from tinyvlm.tokenizer import Tokenizer
from tinyvlm.train import Trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--init-from", required=True, help="pretrain ckpt")
    ap.add_argument("--out", default="runs/sft")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    tok = Tokenizer(args.tokenizer)
    model = TinyVLM(
        vocab_size=tok.vocab_size,
        image_token_id=tok.image_id,
        vision_cfg=cfg["vision"],
        lm_cfg=cfg["lm"],
        connector=cfg["connector"],
    )
    state = torch.load(args.init_from, map_location="cpu")
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if missing or unexpected:
        print(f"[warn] missing={len(missing)} unexpected={len(unexpected)}")

    # a smaller LR for finetuning
    cfg["optim"]["lr"] = cfg["optim"]["lr"] * 0.1

    ds = InstructDataset(args.data, args.image_root, tok,
                         image_size=cfg["vision"]["image_size"])
    loader = DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"] // 2,
        shuffle=True,
        num_workers=4,
        collate_fn=partial(collate_instruct, pad_id=tok.pad_id),
        drop_last=True,
    )

    Trainer(model, loader, cfg, out_dir=args.out).fit()


if __name__ == "__main__":
    main()
