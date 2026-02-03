"""TinyVLM — the full model.

Prefix a sequence of `<image>` tokens with vision embeddings projected into
LM space, then feed the rest of the prompt as normal text tokens. Everything
is autoregressive in the LM.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .connector import LinearConnector, MLPConnector
from .language import TinyLM
from .vision import TinyViT


def build_connector(kind, vision_dim, lm_dim):
    if kind == "linear":
        return LinearConnector(vision_dim, lm_dim)
    if kind == "mlp":
        return MLPConnector(vision_dim, lm_dim)
    raise ValueError(f"unknown connector: {kind}")


class TinyVLM(nn.Module):
    def __init__(self, vocab_size, image_token_id, *,
                 vision_cfg=None, lm_cfg=None, connector="mlp"):
        super().__init__()
        vision_cfg = vision_cfg or {}
        lm_cfg = lm_cfg or {}
        self.vision = TinyViT(**vision_cfg)
        self.lm = TinyLM(vocab_size=vocab_size, **lm_cfg)
        self.connector = build_connector(
            connector,
            vision_dim=vision_cfg.get("dim", 384),
            lm_dim=lm_cfg.get("dim", 512),
        )
        self.image_token_id = image_token_id

    def _embed_with_image(self, images, input_ids):
        """Replace every occurrence of image_token_id with the vision tokens
        from the corresponding image. Returns a sequence of embeddings.
        """
        # naive: assume exactly one <image> token per sequence.
        # If multi-image support becomes useful we'd need to change this.
        vision = self.vision(images)           # [B, N+1, Dv]
        v_proj = self.connector(vision)        # [B, N+1, Dl]

        txt = self.lm.tok(input_ids)           # [B, T, Dl]
        out = []
        for b in range(input_ids.shape[0]):
            mask = input_ids[b] == self.image_token_id
            if mask.sum() != 1:
                raise ValueError(
                    f"expected exactly one image token per sequence, got "
                    f"{mask.sum().item()}"
                )
            pos = int(mask.nonzero(as_tuple=False)[0])
            before = txt[b, :pos]
            after = txt[b, pos + 1:]
            out.append(torch.cat([before, v_proj[b], after], dim=0))
        # pad to max len — callers typically handle that upstream
        lengths = [o.shape[0] for o in out]
        L = max(lengths)
        padded = txt.new_zeros(input_ids.shape[0], L, txt.shape[-1])
        mask = torch.zeros(input_ids.shape[0], L, dtype=torch.bool,
                           device=txt.device)
        for b, o in enumerate(out):
            padded[b, :o.shape[0]] = o
            mask[b, :o.shape[0]] = True
        return padded, mask

    def forward(self, images, input_ids, labels=None):
        embeds, mask = self._embed_with_image(images, input_ids)
        # build a 2D mask that's causal AND drops padding
        T = embeds.shape[1]
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool,
                                       device=embeds.device))
        pad_mask = mask.unsqueeze(1) & mask.unsqueeze(2)
        attn_mask = causal.unsqueeze(0) & pad_mask

        hidden = self.lm.forward_embeds(embeds, attn_mask=attn_mask)
        logits = self.lm.head(hidden)

        loss = None
        if labels is not None:
            # labels must align with embeds (caller responsibility)
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return {"logits": logits, "loss": loss}
