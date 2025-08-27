"""Simple greedy / top-k generation loop for TinyVLM."""
import torch
import torch.nn.functional as F


@torch.inference_mode()
def generate(model, images, input_ids, tokenizer,
             max_new_tokens=64, temperature=1.0, top_k=None, eos_id=None):
    """Autoregressive decode. `input_ids` must already include the <image>
    and any prompt text. Images are batch-aligned to input_ids.
    """
    model.eval()
    device = next(model.parameters()).device
    images = images.to(device)
    ids = input_ids.to(device)

    # encode once; then we extend the prompt one token at a time
    for _ in range(max_new_tokens):
        out = model(images, ids)
        logits = out["logits"][:, -1, :]
        if temperature != 1.0:
            logits = logits / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, k=top_k, dim=-1)
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        next_id = torch.argmax(probs, dim=-1, keepdim=True) if temperature == 0 \
                  else torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=-1)
        if eos_id is not None and (next_id == eos_id).all():
            break
    return ids


def decode_batch(ids, tokenizer, skip_prompt_len=None):
    out = []
    for row in ids.tolist():
        if skip_prompt_len is not None:
            row = row[skip_prompt_len:]
        out.append(tokenizer.decode(row))
    return out
