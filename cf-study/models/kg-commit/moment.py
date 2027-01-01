"""KG-Commit as it stood when it scored a commit.

The model learns along the way, so every commit is scored by the model of its moment. A Project holds one scored project
(train.py score). Its score() gives the full model's score for any version of a commit, with everything else as it was
at that moment: the earlier commits, their labels, the weights of the links, the word risks and the fitted parts. For
the commit as it is, this is the score in scores.csv.

The links are scored exactly as in the authors' replay, with the version's links in place of the commit's own. Only the
weight of a kind of link stays as it was: how rare a word or a kind of change is does not depend on one edit.
"""
import json
import pickle
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import words

SWITCH = 200                                # the text part joins after this many scored commits (the paper's S@200)
# The dense columns of the text part: 1 prior, 5 kinds of word, 14 about the message, 6 about the time of the commit.
MESSAGE, TIME = slice(6, 20), slice(20, 26)
PARTS = ("history", "message", "code_text", "time")     # what a version can be scored without


def steady_models():
    """Make every logistic regression of the authors' replay give the same numbers each time.

    liblinear shuffles its data with a random seed, and the maths library rounds differently with another number of
    threads. Either moves a score by up to 0.002. With a fixed seed and one thread, a part that is fitted again on its
    own is the part the replay used.
    """
    import run_final_config
    import run_final_fusion
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    class Steady(LogisticRegression):
        def fit(self, rows, labels):
            self.set_params(random_state=0)
            with threadpool_limits(1):
                return super().fit(rows, labels)

    run_final_config.LogisticRegression = run_final_fusion.LogisticRegression = Steady
    return Steady


def learnt_from(y, begin, first, at, gap, block):
    """The fitted part that scores commit `at` was fitted on y[begin:this]. None when it never could be fitted.

    The stacking loops of run_final_fusion.eval_subset and run_final_config.eval_stack: scoring starts at `first`, and
    after every block the part is fitted again on all but the last `gap` labels.
    """
    def enough(end):
        return end - begin >= 2 and len(set(y[begin:end])) > 1

    for done in range((at - first) // block, 0, -1):
        end = max(begin, first + done * block - gap)
        if enough(end):
            return end
    end = max(begin, first - gap)
    end = end if enough(end) else first
    return end if enough(end) else None


@dataclass
class Version:
    """What the model reads of one version of a commit."""

    links: Counter                          # "F:<file>", "D:<author>", "Tast:<kind of change>", "S:<kind>:<word>"
    said: list                              # its words as (source, kind, word), words.spoken_by
    weights: dict                           # and their weights
    message: str
    added: float                            # lines added and deleted in all files
    deleted: float
    without: frozenset = field(default_factory=frozenset)   # parts of the input to leave out (PARTS)
    context: np.ndarray | None = None       # its project context, when it touches fewer files than the commit

    def changed(self, **values):
        return replace(self, **values)

    def kinds(self):
        return [(hub[5:], n) for hub, n in self.links.items() if hub.startswith("Tast:")]


class Project:
    def __init__(self, work, name):
        from protocol import BLOCK, GAP, WARMUP_FRAC, init_window
        self.name, self.out, self.block, self.gap = name, work / "outputs" / name, BLOCK, GAP
        with open(self.out / "links.pkl", "rb") as f:
            self.commits, self.cids, y, self.files, self.devs, tokens, self.linked = pickle.load(f)
        self.y, self.changes = np.asarray(y), tokens["ast"]
        with np.load(self.out / "parts.npz") as saved:
            self.parts = {k: saved[k] for k in saved.files}
        self.start = int(self.parts["start"])
        self.begin = self.start + int(self.parts["first"])                  # the first scored commit
        self.text = sp.load_npz(self.out / "text.npz")
        self.place = {c: i for i, c in enumerate(self.cids)}
        self.labels = self.y[self.begin:]
        self.again = int(len(self.labels) * WARMUP_FRAC)                    # the last step starts up once more
        self.ready = self.again + init_window(self.labels, self.again)
        self.cut = max(self.ready, SWITCH)
        self.fitted = steady_models()
        saved = json.loads((self.out / "words.json").read_text(encoding="utf-8"))
        self.vocabulary = words.Vocabulary.load(saved)
        self.past = words.PastWords.load(saved, sp.load_npz(self.out / "words.npz"), self.y)
        self._link_everything()

    # ----------------------------------------------------------------- the links
    def entries(self, commit):
        """A commit's links in the order of run_final_experiments.build_graph."""
        yield from (("F:" + f, 1.0) for f in self.files.get(commit, ()))
        if commit in self.devs:
            yield "D:" + self.devs[commit], 1.0
        yield from (("Tast:" + kind, float(n)) for kind, n in self.changes.get(commit, ()))
        yield from (("S:" + word, float(n)) for word, n in self.linked.get(commit, ()))

    def _link_everything(self):
        self.column, rows, columns, counts = {}, [], [], []
        for i, commit in enumerate(self.cids):
            for hub, n in self.entries(commit):
                rows.append(i)
                columns.append(self.column.setdefault(hub, len(self.column)))
                counts.append(n)
        seen_in = np.bincount(columns, minlength=len(self.column))
        self.rarity = np.log(1.0 + len(self.cids) / seen_in)
        weights = np.array(counts) * self.rarity[columns]
        self.graph = sp.csr_matrix((weights, (rows, columns)), shape=(len(self.cids), len(self.column)))
        self.turned = self.graph.T.tocsr()
        self.hub_mass = np.asarray(self.graph.sum(0)).ravel()
        self.commit_mass = np.asarray(self.graph.sum(1)).ravel()

    @lru_cache(maxsize=4)                                                   # noqa: B019  (a project lives all along)
    def _votes(self, past):
        """For every hub, how much its past commits weigh, and how much of that is buggy."""
        known = self.turned[:, :past]
        return known @ self.y[:past].astype(float), np.asarray(known.sum(1)).ravel()

    def link_scores(self, i, versions):
        """RN and PPR for versions of commit i (kg_methods.rn_scores and _ppr)."""
        past = self.start + (i - self.start) // self.block * self.block
        hubs, extra = len(self.column), {}                                  # hubs that no commit has yet come last
        entries = []
        for k, version in enumerate(versions):
            for hub, n in version.links.items():
                column = self.column.get(hub)
                if column is None:
                    column = hubs + extra.setdefault(hub, len(extra))
                    entries.append((column, k, n * np.log(1.0 + len(self.cids))))
                else:
                    entries.append((column, k, n * self.rarity[column]))
        own = np.zeros((hubs + len(extra), len(versions)))
        for column, k, weight in entries:
            own[column, k] += weight

        buggy, total = self._votes(past)
        up, down = buggy @ own[:hubs], total @ own[:hubs]
        rn = np.where(down > 0, up / np.maximum(down, 1e-9), self.y[:past].mean())

        # The authors walk from the past commits to this one. Walking back from this one visits the same paths, and one
        # walk serves both the buggy and the clean past. Only this commit's row differs between versions.
        before = np.asarray(self.graph[i].todense()).ravel()
        change = own[:hubs] - before[:, None]
        hub_mass = np.concatenate([self.hub_mass[:, None] + change, own[hubs:]])
        commit_mass = np.repeat(self.commit_mass[:, None], len(versions), 1)
        commit_mass[i] = own.sum(0)
        hub_mass[np.abs(hub_mass) < 1e-12], commit_mass[commit_mass == 0] = 1.0, 1.0
        alpha, steps = 0.15, 40                                             # _ppr's own settings
        at = np.zeros_like(commit_mass)
        at[i] = 1.0
        reached = np.zeros_like(at)
        for step in range(1, steps + 1):
            if step % 2:
                on_hubs = np.concatenate([self.turned @ at + change * at[i], own[hubs:] * at[i]]) / hub_mass
            else:
                here = (own * on_hubs).sum(0)
                at = self.graph @ on_hubs[:hubs]
                at[i] = here
                at /= commit_mass
                reached += at * (1 - alpha) ** step * (alpha if step < steps else 1.0)
        labels = self.y[:past]
        from_buggy, from_clean = (reached[:past][labels == v].sum(0) / max((labels == v).sum(), 1) for v in (1, 0))
        return rn, from_buggy / (from_buggy + from_clean + 1e-12)

    # ----------------------------------------------------------------- the text
    @lru_cache(maxsize=3)                                                   # noqa: B019
    def _text_model(self, until):
        if until < 2 or len(set(self.y[:until])) < 2:
            return None, None
        model = self.fitted(max_iter=1500, class_weight="balanced", solver="liblinear")
        return (model.fit(self.text[:until], self.y[:until]),
                np.asarray(self.text[:until, :TIME.stop].mean(0)).ravel())

    @lru_cache(maxsize=3)                                                   # noqa: B019
    def _risks(self, now):
        return self.past.risks(now) if now else None

    def text_scores(self, i, versions):
        """G for versions of commit i (run_final_fusion.channel_score, fitted again every second block)."""
        import cstg_consistency
        from cstg_online_features import PROP_REFRESH
        number = (i - self.start) // self.block
        until = self.start + number // 2 * 2 * self.block
        model, mean = self._text_model(until)
        if model is None:
            return np.full(len(versions), self.y[:self.start + number * self.block].mean())
        commit, risks = self.cids[i], self._risks(i // PROP_REFRESH * PROP_REFRESH)
        dense, documents = [], []
        for v in versions:
            skip = ("m" if "message" in v.without else "") + ("ar" if "code_text" in v.without else "")
            said = [w for w in v.said if w[0] not in skip] if skip else v.said
            prior, kinds = self.past.prior_and_kinds(said, v.weights, i, risks)
            about = {**self.commits[commit], "message": v.message, "la": v.added, "ld": v.deleted}
            consistent = cstg_consistency.build({commit: about}, {commit: v.kinds()}, self.files, [commit])[0][0]
            row = np.concatenate([[prior], kinds, consistent])
            for part, columns in (("message", MESSAGE), ("time", TIME)):
                if part in v.without:
                    row[columns] = mean[columns]                            # as if nothing were known about it
            dense.append(row)
            documents.append(words.document(said, v.weights))
        rows = sp.hstack([sp.csr_matrix(np.array(dense)), words.hashed(documents)]).tocsr()
        return model.predict_proba(rows)[:, 1]

    # ----------------------------------------------------------------- the whole model
    @lru_cache(maxsize=8)                                                   # noqa: B019
    def _stack(self, used, until):
        columns = [np.nan_to_num(self.parts[m][self.start:until], nan=self.y[:self.start].mean()) for m in used]
        return self.fitted(max_iter=1500, class_weight="balanced", solver="lbfgs").fit(
            np.column_stack(columns), self.y[self.start:until])

    @lru_cache(maxsize=4)                                                   # noqa: B019
    def _last(self, until):
        from sklearn.preprocessing import StandardScaler
        switched = np.concatenate([self.parts["f"][:SWITCH], self.parts["fg"][SWITCH:]])
        rows = self._joined(switched[self.again:until], self.parts["context"][self.again:until])
        scaler = StandardScaler().fit(rows)
        model = self.fitted(max_iter=1500, class_weight="balanced", penalty="l1", C=0.2, solver="liblinear")
        return scaler, model.fit(scaler.transform(rows), self.labels[self.again:until])

    def _joined(self, scores, context):
        return np.nan_to_num(np.column_stack([scores, context]), nan=float(self.labels[:self.again].mean()),
                             posinf=0.0, neginf=0.0)

    def _stacked(self, used, i, scores):
        until = learnt_from(self.y, self.start, self.begin, i, self.gap, self.block)
        if until is None:
            return np.full(len(scores[0]), self.y[:i].mean())
        return self._stack(used, until).predict_proba(np.column_stack(scores))[:, 1]

    def score(self, i, versions):
        """The full model's score for versions of commit i, from 0 to 1."""
        rn, ppr = self.link_scores(i, versions)
        at = i - self.begin
        if at < self.cut:                                                   # the paper's start: links only
            return np.clip(self._stacked(("RN", "PPR"), i, [rn, ppr]), 0, 1)
        text = self.text_scores(i, versions)
        scores = self._stacked(("RN", "PPR", "G"), i, [rn, ppr, text])
        until = learnt_from(self.labels, self.again, self.ready, at, self.gap, self.block)
        if until is None:
            return np.clip(scores, 0, 1)
        scaler, model = self._last(until)
        own = self.parts["context"][at]
        rows = self._joined(scores, np.stack([own if v.context is None else v.context for v in versions]))
        for k, version in enumerate(versions):
            if "history" in version.without:
                rows[k, 1:] = scaler.mean_[1:]
        return np.clip(model.predict_proba(scaler.transform(rows))[:, 1], 0, 1)

    @lru_cache(maxsize=256)                                                 # noqa: B019
    def threshold(self, i):
        """The decision threshold when commit i was scored (online_jit.online_decisions)."""
        from online_jit import _best_threshold
        tuned = (i - self.begin) // 150 * 150                               # again after every 150 scored commits
        known = tuned - self.gap
        if tuned < 300 or len(set(self.labels[:known])) < 2:
            return 0.5
        return _best_threshold(self.labels[:known], np.clip(self.parts["full"][:known], 0, 1))

    def saved_score(self, i):
        return float(self.parts["full"][i - self.begin])
