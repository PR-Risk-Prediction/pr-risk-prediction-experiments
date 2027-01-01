"""The words KG-Commit reads in a commit's message and changed lines, with the authors' functions (inference/cstg.py).

The authors fit the words together with a table of which words occur together (cstg.CSTG.fit). That table fills the
memory for large projects, and the scores never use it. So the word list is made here in the same way, without it.
"""
import math
import os
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

TOP = 20            # MENTIONS_TOPK in inference/ingest_cstg.py
LEARNT_FROM = 0.70  # inference/validate_cstg.py: the word list comes from the oldest 70% of the commits
MIN_COMMITS = 3     # cstg.CSTG: a word must occur in at least this many of them


def commit_texts(clone, commits):
    """What `git show` prints for each commit, in the order given. On Kafka this text gives the paper's scores."""
    show = subprocess.Popen(["git", "--no-optional-locks", "-C", str(clone), "show", "--stdin", "--no-color"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    asked = ("\n".join(commits) + "\n").encode()
    threading.Thread(target=lambda: (show.stdin.write(asked), show.stdin.close())).start()
    texts, lines, waiting = [], [], iter(commits)
    following = next(waiting, None)
    for line in show.stdout:
        if following and line.startswith(b"commit " + following.encode()):
            texts.append(lines)
            lines, following = [], next(waiting, None)
        lines.append(line)
    texts.append(lines)
    if show.wait() or following:
        raise RuntimeError(f"git show stopped before {following} in {clone}")
    return [b"".join(t).decode("utf-8", "replace") for t in texts[1:]]


def start(code):
    global CSTG
    os.environ.setdefault("KGC_PROJECT", "zookeeper")
    if str(code) not in sys.path:
        sys.path[:0] = [str(code), str(code / "inference")]
    import cstg as CSTG  # noqa: N812


def weights_of(words):
    return CSTG.graph_of_words_weights(words) if words else {}


def tokens_of(text):
    """The words of a piece of code as (kind, word)."""
    return CSTG._tokens(text, code=True)


def spoken_by(text):
    """A commit's words as [(source, kind, word)] with their weights. The source is m, a or r: message, added, removed.

    The same words in the same order are what cstg.commit_terms reads, and what cstg_online_features._parse_all()
    returns for a commit.
    """
    parts = CSTG.parse_commit_text(text)
    found = [(source, kind, word) for source, field in (("m", "message"), ("a", "added"), ("r", "removed"))
             for kind, word in CSTG._tokens(parts[field], code=True)][:4000]
    return found, weights_of([word for _, _, word in found])


class Vocabulary:
    """The words the links may use. The authors learn them from the oldest 70% of the commits."""

    def __init__(self, spoken):
        self.kind, seen_in, learnt = {}, Counter(), int(LEARNT_FROM * len(spoken))
        for found, _ in spoken[:learnt]:
            for _, k, word in found:
                self.kind.setdefault(word, k)
            seen_in.update({word for _, _, word in found})
        self.idf = {w: math.log((1 + learnt) / (1 + n)) + 1 for w, n in sorted(seen_in.items()) if n >= MIN_COMMITS}

    @classmethod
    def load(cls, saved):
        vocabulary = cls.__new__(cls)
        vocabulary.kind, vocabulary.idf = saved["kind"], saved["idf"]
        return vocabulary

    def known(self, found):
        return [word for _, _, word in found if word in self.idf]

    def best(self, weights):
        """A commit's top words as "kind:word", what the graph's MENTIONS links hold."""
        import numpy as np
        words = sorted(weights)                                          # the order of the authors' columns
        order = np.argsort(-np.array([weights[w] * self.idf[w] for w in words]))[:TOP] if words else []
        return [f"{self.kind[words[i]]}:{words[i]}" for i in order]


def read_words(code, texts, jobs=4):
    """(links, spoken) for the texts of all commits, oldest first.

    links: for each commit its top words as [("kind:word", 1.0)], in the form the authors' loader returns.
    spoken: spoken_by() for each commit.
    """
    with ProcessPoolExecutor(jobs, initializer=start, initargs=(code,)) as pool:
        spoken = list(pool.map(spoken_by, texts, chunksize=8))
        vocabulary = Vocabulary(spoken)
        weights = pool.map(weights_of, [vocabulary.known(found) for found, _ in spoken], chunksize=8)
        return [[(word, 1.0) for word in vocabulary.best(w)] for w in weights], spoken


# --------------------------------------------------------------------------- the text part, G
KINDS = ("code", "bug", "action", "error", "nl")


def _related(past, seen, commits, least, chunk=4000):
    """The word pairs that occur together often enough, as a symmetric matrix of their NPMI."""
    import numpy as np
    import scipy.sparse as sp
    keep = np.flatnonzero(seen >= 2)                                     # a pair needs both words twice
    small, share = past[:, keep].tocsc(), seen[keep] / commits
    rows, columns, values = [], [], []
    for start in range(0, len(keep), chunk):                             # in slices, so that memory stays small
        together = (small.T @ small[:, start:start + chunk]).tocoo()
        a, b, n = together.row, together.col + start, together.data
        pair = (n >= 2) & (n < commits) & (a != b)                       # a pair in every commit has no NPMI
        a, b, both = a[pair], b[pair], n[pair] / commits
        npmi = np.log(both / (share[a] * share[b])) / -np.log(both)
        near = npmi >= least
        rows.append(keep[a[near]])
        columns.append(keep[b[near]])
        values.append(npmi[near])
    join = np.concatenate
    size = past.shape[1]
    return sp.csr_matrix((join(values), (join(rows), join(columns))), shape=(size, size)) if rows else None


def document(found, weights):
    """The words of one commit as the authors hash them: each once to five times, by its weight."""
    most = max(weights.values()) if weights else 1.0
    return " ".join(part for source, kind, word in found for part in
                    [f"{source}:{kind[:1]}:{word}"] * min(1 + int(4 * weights.get(word, 0) / (most + 1e-9)), 5))


def hashed(documents):
    import cstg_online_features as authors
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(n_features=authors.HASH_DIM, alternate_sign=False,
                             token_pattern=r"[^\s]+").transform(documents)


class PastWords:
    """Which words occurred in which commit, and from that the risk of every word at a moment of the past."""

    def __init__(self, spoken, y):
        import numpy as np
        import scipy.sparse as sp
        self.index, rows, columns = {}, [], []
        for i, (found, _) in enumerate(spoken):
            for word in sorted({word for _, _, word in found}):
                rows.append(i)
                columns.append(self.index.setdefault(word, len(self.index)))
        self.has = sp.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(spoken), max(len(self.index), 1)))
        self.y = np.asarray(y, float)

    @classmethod
    def load(cls, saved, has, y):
        import numpy as np
        past = cls.__new__(cls)
        past.index, past.has, past.y = {w: i for i, w in enumerate(saved["words"])}, has, np.asarray(y, float)
        return past

    def risks(self, now):
        """{word position: risk} as an array after `now` commits, and which words had occurred by then."""
        import cstg_online_features as authors
        import numpy as np
        past, rate = self.has[:now], self.y[:now].mean()
        seen, buggy = np.asarray(past.sum(0)).ravel(), np.asarray(past.T @ self.y[:now]).ravel()
        base = (buggy + 5 * rate) / (seen + 5)
        near = _related(past, seen, now, authors.NPMI_MIN)
        total = np.asarray(near.sum(1)).ravel()
        linked, risk = total > 0, base.copy()
        for _ in range(authors.PROP_ITERS):
            risk = np.where(linked, (1 - authors.PROP_DAMP) * base
                            + authors.PROP_DAMP * (near @ risk) / np.where(linked, total, 1), base)
        return risk, seen > 0

    def prior_and_kinds(self, found, weights, now, risks):
        """The commit's risk from its words, and how much weight each kind of word has. now: its place in time."""
        import numpy as np
        rate, kinds = self.y[:now].mean() if now else 0.0, np.zeros(len(KINDS))
        up = down = 0.0
        for _, kind, word in found if weights else ():
            weight, place = weights.get(word, 0.0), self.index.get(word)
            known = risks is not None and place is not None and risks[1][place]
            up += weight * (risks[0][place] if known else rate)
            down += weight
            kinds[KINDS.index(kind)] += weight
        return (up / down if down else rate), kinds


def text_features(spoken, y, past=None):
    """(hashed text, prior, typed) as cstg_online_features.build_online_streams gives them, in far less memory.

    The authors count every pair of words that ever met in a Python dict, which takes 6 GB for Kafka alone. Here the
    pairs are counted with sparse matrices every time the authors look at them. The numbers are the same up to rounding.
    """
    import cstg_online_features as authors
    import numpy as np
    past, risks = past or PastWords(spoken, y), None
    prior, typed = np.zeros(len(spoken)), np.zeros((len(spoken), len(KINDS)))
    for i, (found, weights) in enumerate(spoken):
        if i % authors.PROP_REFRESH == 0 and i:                          # look at the past again, once per block
            risks = past.risks(i)
        prior[i], typed[i] = past.prior_and_kinds(found, weights, i, risks)
    return hashed([document(found, weights) for found, weights in spoken]), prior, typed
