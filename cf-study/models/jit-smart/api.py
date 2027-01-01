"""JIT-Smart behind the study's contract (docs/contract.md). README.md explains the views.

    code       the cleaned changed lines, as the CodeBERT tokens in the encoder's 512-token window
    text       the commit message's tokens in that window
    features   the 14 change metrics, unscaled

Options: device, batch_size, threshold, and mode (the run's own input mode by default).
"""
from pathlib import Path

from inputs import MARK, MAX_MESSAGE_TOKENS, MAX_TOKENS, METRICS, model_lines, read_commits, replace_spans
from jitsmart import encode, load_run, scaled, score

VIEWS = ["code", "text", "features"]


def load(run, instances, options):
    return JITSmart(run, instances, options)


class JITSmart:
    def __init__(self, run, instances, options):
        self.model, self.tokenizer, self.settings = load_run(run, options.get("device"))
        self.mode = options.get("mode", self.settings["mode"])
        self.batch_size = int(options.get("batch_size", 8))
        self.threshold = float(options.get("threshold", self.settings["threshold"]))
        self.commits = {row["key"]: row for row in read_commits(Path(instances).parent / "commits.jsonl")}

    def info(self):
        return {"name": "jit-smart", "views": VIEWS, "threshold": self.threshold, "mode": self.mode,
                "features": METRICS, "fixed_features": ["fix"],
                "view_ops": {"code": ["replace"], "text": ["replace"], "features": ["set"]}}

    def keys(self):
        return sorted(self.commits)

    def instance(self, key, view):
        commit = self._commit(key, view)
        if view == "features":
            return dict(commit["features"])
        message, code = self._window(commit)
        if view == "text":
            return {"key": key, "message": commit["message"], "tokens": message}
        lines = model_lines(commit, self.mode)
        # The dataset does not say which file a line is from, so the commit is shown as one file.
        return {"key": key, "lines": lines,
                "files": [{"file": 0, "path": key, "tokens": code}]}

    def predict(self, key, view, edit_sets):
        commit = self._commit(key, view)
        encoded, metrics = [], []
        for edits in edit_sets:
            features, message, lines = self._edited(commit, view, edits)
            encoded.append(encode(self.tokenizer, message, lines))
            metrics.append(scaled(features, self.settings["scaler"][commit["split"]]))
        return score(self.model, encoded, metrics, self.batch_size)[0]

    def _commit(self, key, view):
        if view not in VIEWS:
            raise ValueError(f"this model has the views {VIEWS}, not {view!r}")
        return self.commits[key]

    def _edited(self, commit, view, edits):
        features, message = dict(commit["features"]), commit["message"]
        lines = [dict(line) for line in model_lines(commit, self.mode)]
        wanted = "set" if view == "features" else "replace"
        for edit in edits:
            if edit.get("op") != wanted:
                raise ValueError(f"the {view} view allows op {wanted!r}, not {edit.get('op')!r}")
        if view == "features":
            for edit in edits:
                if edit["feature"] not in METRICS or edit["feature"] == "fix":
                    raise ValueError(f"{edit['feature']!r} cannot be set. The model reads fix as a constant.")
                features[edit["feature"]] = float(edit["value"])
        elif view == "text":
            if any(edit.get("field") != "message" for edit in edits):
                raise ValueError("the text view has one field, 'message'")
            message = replace_spans(message, edits)
        else:
            by_line = {}
            for edit in edits:
                if edit.get("file") != 0 or not 1 <= int(edit["line"]) <= len(lines):
                    raise ValueError(f"no line {edit.get('line')} in file {edit.get('file')}")
                by_line.setdefault(int(edit["line"]) - 1, []).append(edit)
            for index, on_line in by_line.items():
                if lines[index]["kind"] != "added":
                    raise ValueError("removed code cannot be edited")
                lines[index]["text"] = replace_spans(lines[index]["text"], on_line)
        return features, message, lines

    def _window(self, commit):
        """The window's tokens: (the message's, the code's). Positions count within each part from 1."""
        message = self._spans(commit["message"])[:MAX_MESSAGE_TOKENS]
        code, left = [], MAX_TOKENS - 2 - len(message)
        for number, line in enumerate(model_lines(commit, self.mode), 1):
            place = {"kind": line["kind"], "head_line": number, "base_line": None}
            code.append({"piece": MARK[line["kind"]], "text": "", "start": None, "end": None, "editable": False,
                         **place})
            for token in self._spans(line["text"]):
                code.append({**token, "editable": token["editable"] and line["kind"] == "added", **place})
            if len(code) >= left:
                break
        for part in (message, code):
            for position, token in enumerate(part, 1):
                token["position"] = position
        for token in message:
            token["field"] = "message"
        return message, code[:left]

    def _spans(self, text):
        """The tokens of a text with the characters each covers. Bytes of a split character are not editable."""
        tokens, start = [], 0
        decoder = self.tokenizer.byte_decoder
        for piece in self.tokenizer.tokenize(text):
            whole = all(c in decoder for c in piece)
            covered = bytes(decoder[c] for c in piece).decode("utf-8", "replace") if whole else piece
            if start is None or text[start:start + len(covered)] != covered:
                start = None                    # a split character: the rest of this text stays read-only
                tokens.append({"piece": piece, "text": "", "start": None, "end": None, "editable": False})
                continue
            tokens.append({"piece": piece, "text": covered, "start": start, "end": start + len(covered),
                           "editable": bool(covered.strip())})
            start += len(covered)
        return tokens
