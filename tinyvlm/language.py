"""Tiny causal language model.

Decoder-only transformer. Small enough to train from scratch on a single
GPU if you really want to, big enough to be a useful VLM backbone when
bootstrapped from a public checkpoint.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MHACausal(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, attn_mask=None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, D // self.heads)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None)
        )
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.proj(out)


class DecoderBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.n1 = nn.RMSNorm(dim)
        self.attn = MHACausal(dim, heads)
        self.n2 = nn.RMSNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio, bias=False),
            nn.SiLU(),
            nn.Linear(dim * mlp_ratio, dim, bias=False),
        )

    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.n1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.n2(x))
        return x


class TinyLM(nn.Module):
    def __init__(self, vocab_size, dim=512, depth=8, heads=8, max_seq=2048):
        super().__init__()
        self.max_seq = max_seq
        self.tok = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList([DecoderBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.tok.weight  # tie

    def forward_embeds(self, embeds, attn_mask=None):
        # embeds: [B, T, D] — allows VLM to inject visual tokens
        B, T, _ = embeds.shape
        if T > self.max_seq:
            raise ValueError(
                f"sequence length {T} exceeds max_seq={self.max_seq}. "
                f"Increase lm.max_seq in your config."
            )
        pos = self.pos(torch.arange(T, device=embeds.device))
        x = embeds + pos
        for b in self.blocks:
            x = b(x, attn_mask=attn_mask)
        return self.norm(x)

    def forward(self, input_ids, attn_mask=None):
        x = self.tok(input_ids)
        return self.head(self.forward_embeds(x, attn_mask))
