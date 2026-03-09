"""Instruction-tuning dataset (stage 2).

JSONL format:
  {"image": "relpath.jpg",
   "question": "What color is the cat?",
   "answer": "The cat is black."}

We mask the image + question tokens from the loss so the model only trains
on predicting the answer.
"""
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .dataset import default_image_transform
from .tokenizer import Tokenizer


class InstructDataset(Dataset):
    def __init__(self, jsonl_path, image_root, tokenizer: Tokenizer,
                 max_text_tokens=160, image_size=224):
        self.items = [json.loads(l) for l in open(jsonl_path, encoding="utf-8")]
        self.image_root = Path(image_root)
        self.tok = tokenizer
        self.max_text_tokens = max_text_tokens
        self.image_tf = default_image_transform(image_size)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img = self.image_tf(Image.open(self.image_root / it["image"]).convert("RGB"))

        q_ids = self.tok.encode(it["question"], add_bos=False, add_eos=False)
        a_ids = self.tok.encode(it["answer"], add_bos=False, add_eos=True)

        input_ids = [self.tok.bos_id, self.tok.image_id] + q_ids + a_ids
        # mask everything up to and including the question
        loss_mask = [0] * (2 + len(q_ids)) + [1] * len(a_ids)

        input_ids = input_ids[: self.max_text_tokens]
        loss_mask = loss_mask[: self.max_text_tokens]
        return {
            "image": img,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.long),
        }


def collate_instruct(batch, pad_id):
    images = torch.stack([b["image"] for b in batch])
    T = max(b["input_ids"].shape[0] for b in batch)
    ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), T), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["input_ids"].shape[0]
        ids[i, :L] = b["input_ids"]
        # label = token id wherever loss_mask==1, else -100
        labels[i, :L] = torch.where(
            b["loss_mask"] == 1, b["input_ids"], torch.tensor(-100)
        )
    return {"images": images, "input_ids": ids, "labels": labels}
