"""Thin wrapper around a sentencepiece tokenizer.

We reserve a few special tokens for VLM use:
  <pad>, <bos>, <eos>, <image>
The `<image>` token marks the position where vision tokens get spliced in.
"""
import sentencepiece as spm


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<image>"]


class Tokenizer:
    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.pad_id = self.sp.piece_to_id("<pad>")
        self.bos_id = self.sp.piece_to_id("<bos>")
        self.eos_id = self.sp.piece_to_id("<eos>")
        self.image_id = self.sp.piece_to_id("<image>")
        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text, add_bos=True, add_eos=True):
        ids = self.sp.encode(text)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids):
        ids = [i for i in ids if i >= 0]
        return self.sp.decode(ids)
