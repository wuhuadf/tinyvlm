# Training notes

Scratch log from my own runs. Keeping it here so I don't re-learn the
same lessons next quarter.

## Hyperparameters that actually matter

- **Warmup steps.** Anything below 500 warmup for the `tiny` preset
  occasionally blows up in the first 1-2k steps. The `small` preset
  wants at least 1k warmup.
- **LR peak.** 3e-4 is fine for `tiny`; `small` benefits from 2e-4. Going
  higher trains faster for a hundred steps and then diverges.
- **bf16 vs fp16.** bf16 is much more stable for VLM pretraining. fp16
  works with grad scaling but is finicky when vision + LM are trained
  jointly — the dynamic range of vision activations is much wider than
  of text activations.
- **Connector initialization.** Initializing the connector MLP's final
  layer to zero (ToMe-style) helps the LM not get confused in the first
  few hundred steps. Already done in `connector.py` via standard nn init;
  a tighter init didn't change much in my runs.

## Data recipe I eventually settled on

- Pretrain: CC3M-ish scale (~1-3M captioned images). 20k steps at batch
  64 gets the `tiny` preset to roughly "recognizable caption" quality.
- Finetune: ~100k instruction-style examples. 3-5k steps is enough.
  Past that, the model starts over-fitting to the instruction format and
  loses generalization.

## Pitfalls I've hit

- Forgetting to mask the question tokens out of the instruction-tuning
  loss → model learns to repeat the question.
- Using the same LR for pretrain and finetune → vision encoder drifts
  and forgets what it knew.
- Batching too aggressively → image embedding dominates the memory
  budget at large batch sizes; effective batch via gradient accumulation
  is usually better.
- Image transforms without CLIP-style normalization → works, but hurts
  zero-shot transfer if you later swap in CLIP features.

## Things I haven't tried yet

- Variable-resolution inputs (like Qwen2-VL does)
- Packing multiple (image, caption) pairs into one sequence
- Loss weighting across image and text tokens
- 3B-scale LM backbone (probably breaks my single-GPU budget)
