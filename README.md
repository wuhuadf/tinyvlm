# TinyVLM 🔦

## The problem

I kept wanting to poke at vision-language models — inject a new connector,
swap the tokenizer, try a weird training curriculum — and every time I
reached for an existing codebase I ended up fighting it instead of
experimenting. LLaVA's repo is great but opinionated. Open-source VLM
frameworks are even more so. For an afternoon of hacking, you want
something you can actually read end-to-end in under half an hour.

## Our approach

A vision-language model that fits in ~500 lines of core code. No dispatch
layers, no training framework, no factory-of-factories. Pure PyTorch. If
you want to change something, you edit that file.

It's not going to beat a 70B-param frontier model. It's not trying to.
What it *is* good at is being a clean scaffold for research hacks:
connector ablations, pruning experiments, continual learning, anything
where the last thing you want is to debug someone else's abstractions.

## Show me

```python
from tinyvlm.model import TinyVLM
from tinyvlm.tokenizer import Tokenizer

tok = Tokenizer("configs/spm.model")
model = TinyVLM(
    vocab_size=tok.vocab_size,
    image_token_id=tok.image_id,
    vision_cfg=dict(image_size=224, patch_size=16, dim=384, depth=6, heads=6),
    lm_cfg=dict(dim=512, depth=8, heads=8, max_seq=1024),
    connector="mlp",
)

# images: [B, 3, 224, 224]
# input_ids: [[bos, <image>, "a photo of", <eos>], ...]
out = model(images, input_ids, labels=input_ids)
print(out["loss"])
```

That's it. No config system required to get a forward pass.

## Getting started

```bash
git clone https://github.com/wuhuadf/tinyvlm
cd tinyvlm
pip install -e .
```

### Pretrain (caption LM loss)

```bash
python scripts/pretrain.py \
  --config configs/tiny.yaml \
  --tokenizer path/to/spm.model \
  --data data/captions.jsonl \
  --image-root data/images \
  --out runs/pretrain-tiny
```

`captions.jsonl` is one JSON per line with `{"image": "relpath.jpg", "caption": "..."}`.

### Chat with a checkpoint

```bash
python scripts/chat.py \
  --config configs/tiny.yaml \
  --ckpt runs/pretrain-tiny/final.pt \
  --tokenizer path/to/spm.model \
  --image examples/cat.jpg \
  --prompt "Describe this image: "
```

## How it works

| Component    | File                   | What it does |
|--------------|------------------------|--------------|
| Vision       | `tinyvlm/vision.py`    | Tiny ViT with a CLS token. `[B, 3, H, W] → [B, N+1, D_v]` |
| Connector    | `tinyvlm/connector.py` | Linear or MLP projection `D_v → D_lm` |
| Language     | `tinyvlm/language.py`  | Decoder-only transformer (RMSNorm + SiLU MLP, tied embeddings) |
| Full model   | `tinyvlm/model.py`     | Splices projected vision tokens in at the `<image>` position |
| Tokenizer    | `tinyvlm/tokenizer.py` | SentencePiece wrapper with reserved `<image>` token |
| Dataset      | `tinyvlm/dataset.py`   | Caption and instruction datasets + collates |
| Train loop   | `tinyvlm/train.py`     | AdamW + cosine-warmup, bf16 AMP, periodic checkpoints |
| Generate     | `tinyvlm/generate.py`  | Greedy / top-k decode |

### The splicing trick

Every input sequence has exactly one `<image>` token. At forward time we
replace that position with the projected vision tokens:

```
input ids:    [bos, <image>, "a", "cat", eos]
embeds after: [bos_e, v_0, v_1, ..., v_N, a_e, cat_e, eos_e]
```

An attention mask keeps vision tokens non-causal among themselves (so
patch information can flow bidirectionally) while the overall sequence
is causal for the LM. That's the entire VLM "architecture" — everything
else is standard transformer training.

## Roadmap

- [x] Tiny ViT + decoder-only LM + MLP connector
- [x] Pretrain loop with cosine LR
- [x] Greedy / top-k generation
- [x] SentencePiece tokenizer
- [x] Instruction finetuning script
- [x] Support bootstrapping from a public CLIP vision tower
- [ ] Per-image-resolution bucketed batching

## Training notes

See [`docs/training-notes.md`](docs/training-notes.md) for hyperparams
that actually matter and pitfalls I've hit.

## Why "tiny"?

Because I wanted it small enough to read on a plane. The `tiny` config has
~30M vision + ~30M LM parameters. It fits on a laptop. The `small` config
is closer to usable but still fits comfortably on one consumer GPU.

If you want frontier quality, go use Qwen2-VL or InternVL. If you want to
understand how a VLM works by staring at 500 lines of readable PyTorch,
you're in the right place.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
