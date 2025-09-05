"""Interactive chat-ish demo. Load a checkpoint, caption an image."""
import argparse

import torch
import yaml
from PIL import Image

from tinyvlm.dataset import default_image_transform
from tinyvlm.generate import decode_batch, generate
from tinyvlm.model import TinyVLM
from tinyvlm.tokenizer import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.7)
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
    state = torch.load(args.ckpt, map_location="cuda")
    model.load_state_dict(state["model"])
    model.cuda().eval()

    img = Image.open(args.image).convert("RGB")
    img = default_image_transform(cfg["vision"]["image_size"])(img).unsqueeze(0)

    prompt_ids = [tok.bos_id, tok.image_id]
    if args.prompt:
        prompt_ids += tok.encode(args.prompt, add_bos=False, add_eos=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    out = generate(
        model, img, input_ids, tok,
        max_new_tokens=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_id=tok.eos_id,
    )
    text = decode_batch(out, tok, skip_prompt_len=len(prompt_ids))[0]
    print(text)


if __name__ == "__main__":
    main()
