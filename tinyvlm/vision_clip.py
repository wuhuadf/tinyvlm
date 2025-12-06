"""Optional: bootstrap the vision encoder from a public CLIP checkpoint.

Saves a ton of pretraining compute if you don't care about the ideological
purity of "tiny vlm trained entirely from scratch". The interface matches
`TinyViT` so it's a drop-in replacement.
"""
from typing import Any

import torch
import torch.nn as nn


class CLIPVisionTower(nn.Module):
    """Wraps an open_clip ViT so it returns [B, N+1, D] like TinyViT."""

    def __init__(self, model_name="ViT-L-14", pretrained="openai",
                 select_layer: int | None = -2):
        super().__init__()
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.visual = model.visual
        self.select_layer = select_layer

        # cache the output dim
        self.out_dim = self.visual.output_dim if hasattr(
            self.visual, "output_dim"
        ) else None

    def _get_hidden_states(self, x):
        # open_clip's forward only returns the cls embedding; we want the
        # patch tokens. Monkey a tiny bit of the internal path.
        vis = self.visual
        if hasattr(vis, "transformer"):
            x = vis.conv1(x)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            cls = vis.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
            x = torch.cat([cls, x], dim=1) + vis.positional_embedding.to(x.dtype)
            x = vis.ln_pre(x)
            # transformer expects [N, B, D] in open_clip < 3.x
            x = x.permute(1, 0, 2)
            for i, block in enumerate(vis.transformer.resblocks):
                x = block(x)
                if self.select_layer is not None and i == (
                    len(vis.transformer.resblocks) + self.select_layer
                ) % len(vis.transformer.resblocks):
                    break
            x = x.permute(1, 0, 2)
            return vis.ln_post(x)
        raise RuntimeError("unsupported open_clip version; adjust hidden-state path")

    def forward(self, x):
        with torch.amp.autocast("cuda", enabled=False):
            x = x.float()
        return self._get_hidden_states(x)
