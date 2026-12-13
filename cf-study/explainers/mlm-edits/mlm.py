"""
Replacement proposals from CodeBERT's masked language model, microsoft/codebert-base-mlm (decision D5:
the same pre-trained model as the encoder the model to explain uses, as in Cito et al.'s setup).

A window is the sequence of subwords the model's encoder reads, as the view lists them. To propose
replacements for a set of positions, the positions are masked in their windows, the masked language
model scores every subword at each mask, and the joint replacements with the highest summed
log-probability are kept. A proposal is dropped when it is the token itself, a special token, white space
or a line break, or when it would add or remove the space before the token (the piece's leading "Ġ"), so
that an edit replaces one token's characters and nothing around them.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

# Loading .bin weights makes transformers start a download of converted weights in a thread that is not a
# daemon. A stalled download would keep the finished method from exiting.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

MODEL = "microsoft/codebert-base-mlm"
SPACE = "Ġ"


class Proposer:
    def __init__(self, device: str | None = None, model_name: str = MODEL, batch: int = 32):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name).to(self.device).eval()
        # The prediction head is applied at the masked positions only. Over every position of a batch the
        # vocabulary's scores take gigabytes, more than a 4 GB laptop GPU holds beside the model's encoder.
        self.base, self.head = self.model.base_model, self.model.lm_head
        self.batch = batch
        self.special = set(self.tokenizer.all_special_ids)
        self.windows: dict[str, list[int]] = {}
        self._usable: dict[int, bool] = {}

    def load_windows(self, windows: dict[str, list[str]]) -> None:
        """The windows of one instance: for each unit, its subwords in order, without <s> and </s>."""
        unk = self.tokenizer.unk_token_id
        self.windows = {}
        for unit, pieces in windows.items():
            ids = self.tokenizer.convert_tokens_to_ids(list(pieces))
            if unk in ids and self.tokenizer.unk_token not in pieces:
                raise ValueError(f"{MODEL}'s vocabulary lacks a subword of window {unit}")
            self.windows[unit] = [self.tokenizer.cls_token_id, *ids, self.tokenizer.sep_token_id]

    def text_of(self, position, piece: str) -> str:
        """The characters a replacement subword puts in place of the token's own (its leading space stays)."""
        text = self.tokenizer.convert_tokens_to_string([piece])
        return text[1:] if piece.startswith(SPACE) and text.startswith(" ") else text

    def _usable_id(self, token_id: int) -> bool:
        if token_id not in self._usable:
            piece = self.tokenizer.convert_ids_to_tokens(token_id)
            text = self.tokenizer.convert_tokens_to_string([piece])
            body = text[1:] if piece.startswith(SPACE) else text
            self._usable[token_id] = (token_id not in self.special and bool(body.strip())
                                      and not any(ch.isspace() for ch in body))
        return self._usable[token_id]

    def propose(self, sets: Sequence[tuple], k: int) -> list[list[tuple[str, ...]]]:
        """For each set of positions, up to k joint replacements (tuples of subwords), most likely first."""
        torch = self.torch
        # One masked input per (set, window) pair, so positions of one set in one window are masked together.
        inputs, where = [], []
        for s, chosen in enumerate(sets):
            by_unit: dict[str, list[int]] = {}
            for i, position in enumerate(chosen):
                by_unit.setdefault(position.unit, []).append(i)
            for unit, members in by_unit.items():
                ids = list(self.windows[unit])
                for i in members:
                    ids[chosen[i].index] = self.tokenizer.mask_token_id
                inputs.append(ids)
                where.append((s, members))
        options: list[dict[int, list[tuple[float, str]]]] = [{} for _ in sets]
        width = max(4 * k, 20)
        for start in range(0, len(inputs), self.batch):
            batch = inputs[start: start + self.batch]
            length = max(len(ids) for ids in batch)
            ids = torch.full((len(batch), length), self.tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), length), dtype=torch.long)
            for row, values in enumerate(batch):
                ids[row, :len(values)] = torch.tensor(values)
                mask[row, :len(values)] = 1
            masked = [(row, s, i) for row, (s, members) in enumerate(where[start: start + self.batch])
                      for i in members]
            rows = torch.tensor([row for row, _, _ in masked], device=self.device)
            cols = torch.tensor([sets[s][i].index for _, s, i in masked], device=self.device)
            with torch.no_grad():
                hidden = self.base(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).last_hidden_state
                log_probs = torch.log_softmax(self.head(hidden[rows, cols]).float(), dim=-1)
            for n, (_, s, i) in enumerate(masked):
                position = sets[s][i]
                top = torch.topk(log_probs[n], width)
                keep = []
                for value, token_id in zip(top.values.tolist(), top.indices.tolist(), strict=True):
                    piece = self.tokenizer.convert_ids_to_tokens(token_id)
                    if (piece != position.piece and self._usable_id(token_id)
                            and piece.startswith(SPACE) == position.piece.startswith(SPACE)):
                        keep.append((value, piece))
                    if len(keep) == k:
                        break
                options[s][i] = keep
        return [joint(options[s], len(chosen), k) for s, chosen in enumerate(sets)]


def joint(per_position: dict[int, list[tuple[float, str]]], size: int, k: int) -> list[tuple[str, ...]]:
    """The k most likely combinations, one subword per position, by summed log-probability (a beam)."""
    beam: list[tuple[float, tuple[str, ...]]] = [(0.0, ())]
    for i in range(size):
        choices = per_position.get(i, [])
        if not choices:
            return []
        beam = sorted(((total + value, pieces + (piece,)) for total, pieces in beam for value, piece in choices),
                      key=lambda item: -item[0])[:k]
    return [pieces for _, pieces in beam]
