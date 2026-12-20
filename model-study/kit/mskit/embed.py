"""CodeBERT vectors of code, as PR_Risk_Main makes them, for many texts at once.

PR_Risk_Main embeds one text at a time (graph_building/text_embedding/codebert_embedding.py): the text's first
`max_length` tokens, the mean of the last layer over them, scaled to length 1. `CodeBert.embed` does the same in
batches of texts of similar length, so its vectors differ from the stored ones by rounding only. A blank text gets
zeros, as a file without a diff does there.

It runs in PR_Risk_Main's environment (PyTorch and transformers) and reads the model from the Hugging Face cache.
"""

from __future__ import annotations

import os
import sys
from typing import List, Sequence

import numpy as np

MODEL = "microsoft/codebert-base"
DIM = 768
LONGEST = 512           # the positions CodeBERT was trained with, special tokens included


def clean_code_patch(prrisk_main: str):
    """PR_Risk_Main's cleaning of a diff before it is embedded, so every builder reads the same text."""
    folder = os.path.join(prrisk_main, "HeterogeneousGraphBuilding", "graph_building")
    if folder not in sys.path:
        sys.path.append(folder)
    from text_embedding.clean_text import clean_code_patch as clean
    return clean


class CodeBert:
    def __init__(self, batch_tokens: int = 8192):
        """`batch_tokens` bounds a batch, padding included: 8,192 is 16 texts of 512 tokens."""
        # The model is cached. Offline, loading it neither waits for the network nor converts its weights again.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging

        logging.disable_progress_bar()                    # it prints a line per weight into the build's log
        self.torch = torch
        self.batch_tokens = batch_tokens
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
            self.model = AutoModel.from_pretrained(MODEL).to(self.device).eval()
        except OSError as exc:
            raise SystemExit(f"{MODEL} is not in the Hugging Face cache. Run once with HF_HUB_OFFLINE=0 to download "
                             f"it. ({exc})") from exc

    def tokens(self, texts: Sequence[str], max_length: int) -> List[List[int]]:
        """The token ids of each text, cut at max_length with CodeBERT's start and end tokens. Empty for a blank one."""
        if not 8 <= max_length <= LONGEST:
            raise SystemExit(f"max_length must be between 8 and {LONGEST}, not {max_length}")
        if not texts:
            return []
        ids = self.tokenizer(list(texts), truncation=True, max_length=max_length)["input_ids"]
        return [row if text.strip() else [] for text, row in zip(texts, ids)]

    def embed(self, ids: Sequence[List[int]]) -> np.ndarray:
        """One row of 768 numbers per text, from its token ids. Zeros for a blank one."""
        out = np.zeros((len(ids), DIM), dtype=np.float32)
        batch: List[int] = []
        for i in sorted((i for i in range(len(ids)) if ids[i]), key=lambda i: len(ids[i])):
            if batch and (len(batch) + 1) * len(ids[i]) > self.batch_tokens:
                out[batch] = self._forward([ids[j] for j in batch])
                batch = []
            batch.append(i)
        if batch:
            out[batch] = self._forward([ids[j] for j in batch])
        return out

    def _forward(self, batch: List[List[int]]) -> np.ndarray:
        torch = self.torch
        width = max(map(len, batch))
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([row + [pad] * (width - len(row)) for row in batch], device=self.device)
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in batch], device=self.device)
        try:
            with torch.no_grad():
                hidden = self.model(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
                weights = mask.unsqueeze(2).float()
                mean = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)
                return torch.nn.functional.normalize(mean, p=2, dim=1).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        torch.cuda.empty_cache()                          # someone else uses the GPU too: go on with smaller batches
        half = len(batch) // 2
        return np.concatenate([self._forward(batch[:half]), self._forward(batch[half:])])
