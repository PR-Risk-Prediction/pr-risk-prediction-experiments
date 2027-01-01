"""JIT-Smart as the study uses it: the tokenizer, the model, and scores that do not change between calls."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from inputs import MARK, MAX_LINE_TOKENS, MAX_LINES, MAX_MESSAGE_TOKENS, MAX_TOKENS, METRICS
from transformers import AddedToken, RobertaConfig, RobertaModel, RobertaTokenizer

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
CODEBERT = "microsoft/codebert-base"


def add_upstream():
    if not (UPSTREAM / "JITSmart" / "my_util.py").is_file():
        raise SystemExit("the authors' code is missing. Run: "
                         "python -m cfstudy exec models/jit-smart -- python fetch_upstream.py")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


class Tokenizer(RobertaTokenizer):
    """transformers 4.9.1 removed the spaces around [ADD] and [DEL]. Newer versions keep them unless told."""

    def add_special_tokens(self, tokens, *args, **kwargs):
        tokens = {name: [AddedToken(t, lstrip=True, rstrip=True, special=True) if isinstance(t, str) else t
                         for t in value] if isinstance(value, list) else value for name, value in tokens.items()}
        return super().add_special_tokens(tokens, *args, **kwargs)


Tokenizer.__name__ = "RobertaTokenizer"         # or transformers warns that the class does not match


def load_tokenizer(source=CODEBERT):
    tokenizer = Tokenizer.from_pretrained(source)
    tokenizer.add_special_tokens({"additional_special_tokens": list(MARK.values())})
    return tokenizer


def new_model(tokenizer, config):
    add_upstream()
    from JITSmart.concat.model import Model

    encoder = RobertaModel(config)
    encoder.resize_token_embeddings(len(tokenizer))
    return Model(encoder, config, tokenizer, SimpleNamespace(dp_loss_weight=0.3, dl_loss_weight=0.7))


def model_config(source=CODEBERT):
    config = RobertaConfig.from_pretrained(source, attn_implementation="eager")
    config.num_labels, config.feature_size, config.hidden_dropout_prob = 2, len(METRICS), 0.1
    return config


def load_run(run, device=None):
    """(model, tokenizer, settings) of a run folder written by train.py."""
    run = Path(run)
    settings = json.loads((run / "run.json").read_text(encoding="utf-8"))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = load_tokenizer(run / "encoder")
    model = new_model(tokenizer, model_config(run / "encoder"))
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), tokenizer, settings


def scaled(features, scaler):
    """The metrics as the authors scale them. Their bool("False") is True, so fix is 1 for every commit."""
    values = [1.0 if name == "fix" else float(features[name]) for name in METRICS]
    return [(v - m) / s for v, m, s in zip(values, scaler["mean"], scaler["std"], strict=True)]


def scaler_of(rows):
    """Mean and standard deviation of a split. The authors scale each split by its own."""
    table = np.array([[1.0 if n == "fix" else r["features"][n] for n in METRICS] for r in rows], dtype=np.float64)
    std = table.std(axis=0)
    std[std < 1e-9] = 1.0
    return {"mean": table.mean(axis=0).tolist(), "std": std.tolist()}


def encode(tokenizer, message, lines):
    """(input ids, attention mask, line ids) of a message and cleaned lines, as the authors build them."""
    marked = [f"{MARK[line['kind']]} {line['text']}" for line in lines if line["text"].strip()]
    pieces = [tokenizer.tokenize(line) for line in marked]
    added = sum(1 for line in lines if line["kind"] == "added" and line["text"].strip())
    tokens = tokenizer.tokenize(message)[:MAX_MESSAGE_TOKENS]
    for part in (marked[:added], marked[added:]):
        tokens += tokenizer.tokenize("".join(part))
    tokens = [tokenizer.cls_token, *tokens[: MAX_TOKENS - 2], tokenizer.sep_token]
    ids = tokenizer.convert_tokens_to_ids(tokens)
    padding = MAX_TOKENS - len(ids)
    pad = tokenizer.pad_token_id
    grid = [tokenizer.convert_tokens_to_ids(p[:MAX_LINE_TOKENS]) for p in pieces[:MAX_LINES]]
    grid = [row + [pad] * (MAX_LINE_TOKENS - len(row)) for row in grid]
    grid += [[pad] * MAX_LINE_TOKENS for _ in range(MAX_LINES - len(grid))]
    # The authors pad the input with id 0, which is <s>, not <pad>. The attention mask hides it.
    return ids + [0] * padding, [1] * len(ids) + [0] * padding, grid


def locator_logits(han, line_ids):
    """The authors' HAN_MODEL.forward with zero LSTM states. Theirs are random at every call, test included."""
    x = han.dropout(han.embedding(line_ids))
    batch, lines, words, size = x.shape
    x = han.att1(han.lstm1(x.reshape(batch * lines, words, size))[0])
    x = han.att2(han.lstm2(x.reshape(batch, lines, -1))[0])
    return han.fc2(han.relu(han.fc1(x)))


@torch.no_grad()
def score(model, encoded, features, batch_size=8):
    """(probabilities, line scores) for encoded inputs and their scaled metrics."""
    device = next(model.parameters()).device
    probabilities, line_scores = [], []
    for start in range(0, len(encoded), batch_size):
        ids, mask, grid = (torch.tensor(part, device=device)
                           for part in zip(*encoded[start:start + batch_size], strict=True))
        metrics = torch.tensor(features[start:start + batch_size], dtype=torch.float32, device=device)
        hidden = model.encoder(input_ids=ids, attention_mask=mask)[0]
        by_line = locator_logits(model.han_locator, grid)
        logits = (model.classifier(hidden, metrics) + by_line.mean(dim=1)) / 2
        probabilities += torch.softmax(logits, dim=1)[:, 1].tolist()
        line_scores += torch.softmax(by_line, dim=-1)[:, :, 1].tolist()
    return probabilities, line_scores
