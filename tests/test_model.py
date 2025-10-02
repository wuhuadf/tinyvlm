import torch

from tinyvlm.model import TinyVLM


def _make_tiny_vlm(vocab=64, image_id=5):
    return TinyVLM(
        vocab_size=vocab,
        image_token_id=image_id,
        vision_cfg=dict(image_size=32, patch_size=8, dim=32, depth=2, heads=2),
        lm_cfg=dict(dim=64, depth=2, heads=2, max_seq=128),
        connector="mlp",
    )


def test_forward_shape():
    model = _make_tiny_vlm()
    B = 2
    images = torch.randn(B, 3, 32, 32)
    # sequence: [bos, <image>, some, text, eos]
    input_ids = torch.tensor([
        [1, 5, 10, 11, 2],
        [1, 5, 12, 13, 2],
    ])
    out = model(images, input_ids)
    # number of vision tokens = patches + cls = 17
    assert out["logits"].shape == (B, 4 + 17, 64)


def test_loss_backwards():
    model = _make_tiny_vlm()
    images = torch.randn(1, 3, 32, 32)
    input_ids = torch.tensor([[1, 5, 10, 11, 2]])
    labels = input_ids.clone()
    # prepend vision-token positions as -100 so they don't contribute
    pad = torch.full((1, 17), -100, dtype=torch.long)
    labels = torch.cat([labels[:, :2], pad, labels[:, 2:]], dim=1)
    out = model(images, input_ids, labels=labels)
    assert out["loss"] is not None
    out["loss"].backward()
