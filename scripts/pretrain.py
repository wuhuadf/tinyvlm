"""Pretrain: image-caption next-token prediction."""
import argparse
from functools import partial

import yaml
from torch.utils.data import DataLoader

from tinyvlm.dataset import CaptionDataset, collate_pretrain
from tinyvlm.model import TinyVLM
from tinyvlm.tokenizer import Tokenizer
from tinyvlm.train import Trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--out", default="runs/pretrain")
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
    ds = CaptionDataset(args.data, args.image_root, tok,
                        image_size=cfg["vision"]["image_size"])
    loader = DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=4,
        collate_fn=partial(collate_pretrain, pad_id=tok.pad_id),
        drop_last=True,
    )

    Trainer(model, loader, cfg, out_dir=args.out).fit()


if __name__ == "__main__":
    main()
