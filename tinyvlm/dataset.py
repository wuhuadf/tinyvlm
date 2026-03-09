"""Dataset loaders for the pretrain / finetune stages.

Pretrain is caption data (image + caption). Finetune is instruction data
(image + question + answer).
"""
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .tokenizer import Tokenizer


def default_image_transform(size=224):
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],  # CLIP stats
            std=[0.26862954, 0.26130258, 0.27577711],
        ),
    ])


class CaptionDataset(Dataset):
    def __init__(self, jsonl_path, image_root, tokenizer: Tokenizer,
                 max_text_tokens=96, image_size=224):
        self.items = [json.loads(l) for l in open(jsonl_path, encoding="utf-8")]
        self.image_root = Path(image_root)
        self.tok = tokenizer
        self.max_text_tokens = max_text_tokens
        self.image_tf = default_image_transform(image_size)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        img = Image.open(self.image_root / item["image"]).convert("RGB")
        img = self.image_tf(img)

        # Build: <bos> <image> caption <eos>
        caption_ids = self.tok.encode(item["caption"], add_bos=False, add_eos=True)
        input_ids = [self.tok.bos_id, self.tok.image_id] + caption_ids
        input_ids = input_ids[: self.max_text_tokens]
        return {
            "image": img,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
        }


def collate_pretrain(batch, pad_id):
    images = torch.stack([b["image"] for b in batch])
    T = max(b["input_ids"].shape[0] for b in batch)
    ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, : b["input_ids"].shape[0]] = b["input_ids"]
    # labels = ids with pad masked to -100
    labels = ids.clone()
    labels[labels == pad_id] = -100
    return {"images": images, "input_ids": ids, "labels": labels}
