"""30-second demo: build a tiny model on CPU, run a dummy forward pass.

Useful for smoke-testing an install without any weights/data.
"""
import torch

from tinyvlm.model import TinyVLM


def main():
    vocab, image_id = 1024, 5
    model = TinyVLM(
        vocab_size=vocab,
        image_token_id=image_id,
        vision_cfg=dict(image_size=64, patch_size=16, dim=128, depth=2, heads=4),
        lm_cfg=dict(dim=128, depth=2, heads=4, max_seq=128),
        connector="mlp",
    )
    images = torch.randn(1, 3, 64, 64)
    ids = torch.tensor([[1, image_id, 42, 43, 2]])
    out = model(images, ids)
    print(f"logits shape: {out['logits'].shape}")
    n = sum(p.numel() for p in model.parameters())
    print(f"params: {n/1e6:.2f}M")


if __name__ == "__main__":
    main()
