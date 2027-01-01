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


def _start(code):
    global CSTG
    os.environ.setdefault("KGC_PROJECT", "zookeeper")
    sys.path[:0] = [str(code), str(code / "inference")]
    import cstg as CSTG  # noqa: N812


def _terms(text):
    return CSTG.commit_terms(CSTG.parse_commit_text(text))


def _weights(words):
    return CSTG.graph_of_words_weights(words) if words else {}


def _spoken(text):
    """One commit for the text part G: its words with their source (message, added or removed) and their weights."""
    parts = CSTG.parse_commit_text(text)
    found = [(source, kind, word) for source, field in (("m", "message"), ("a", "added"), ("r", "removed"))
             for kind, word in CSTG._tokens(parts[field], code=True)][:4000]
    return found, (CSTG.graph_of_words_weights([word for _, _, word in found]) if found else {})


def read_words(code, texts, jobs=4):
    """(links, spoken) for the texts of all commits, oldest first.

    links: for each commit its top words as [("kind:word", 1.0)], what the graph's MENTIONS links hold.
    spoken: for each commit what cstg_online_features._parse_all() returns for it.
    """
    import numpy as np
    with ProcessPoolExecutor(jobs, initializer=_start, initargs=(code,)) as pool:
        spoken = pool.map(_spoken, texts, chunksize=8)
        terms = list(pool.map(_terms, texts, chunksize=8))
        kind, seen_in, learnt = {}, Counter(), int(LEARNT_FROM * len(texts))
        for found in terms[:learnt]:
            for k, word in found:
                kind.setdefault(word, k)
            seen_in.update({word for _, word in found})
        idf = {w: math.log((1 + learnt) / (1 + n)) + 1 for w, n in sorted(seen_in.items()) if n >= MIN_COMMITS}
        known = [[w for _, w in found if w in idf] for found in terms]
        links = []
        for weights in pool.map(_weights, known, chunksize=8):
            words = sorted(weights)                                      # the order of the authors' columns
            best = np.argsort(-np.array([weights[w] * idf[w] for w in words]))[:TOP] if words else []
            links.append([(f"{kind[words[i]]}:{words[i]}", 1.0) for i in best])
        return links, list(spoken)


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


def text_features(spoken, y):
    """(hashed text, prior, typed) as cstg_online_features.build_online_streams gives them, in far less memory.

    The authors count every pair of words that ever met in a Python dict, which takes 6 GB for Kafka alone. Here the
    pairs are counted with sparse matrices every time the authors look at them. The numbers are the same up to rounding.
    """
    import cstg_online_features as authors
    import numpy as np
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import HashingVectorizer
    n, docs, index, rows, columns = len(spoken), [], {}, [], []
    for i, (found, weights) in enumerate(spoken):
        most = max(weights.values()) if weights else 1.0
        docs.append(" ".join(
            part for source, kind, word in found
            for part in [f"{source}:{kind[:1]}:{word}"] * min(1 + int(4 * weights.get(word, 0) / (most + 1e-9)), 5)))
        for word in sorted({word for _, _, word in found}):
            rows.append(i)
            columns.append(index.setdefault(word, len(index)))
    hashed = HashingVectorizer(n_features=authors.HASH_DIM, alternate_sign=False,
                               token_pattern=r"[^\s]+").transform(docs)
    has = sp.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(n, max(len(index), 1)))
    y, risk = np.asarray(y, float), None
    prior, typed = np.zeros(n), np.zeros((n, len(KINDS)))
    for i, (found, weights) in enumerate(spoken):
        rate = y[:i].mean() if i else 0.0
        if i % authors.PROP_REFRESH == 0 and i:                          # look at the past again, once per block
            past = has[:i]
            seen, buggy = np.asarray(past.sum(0)).ravel(), np.asarray(past.T @ y[:i]).ravel()
            known, base = seen > 0, (buggy + 5 * rate) / (seen + 5)
            near = _related(past, seen, i, authors.NPMI_MIN)
            total = np.asarray(near.sum(1)).ravel()
            linked, risk = total > 0, base.copy()
            for _ in range(authors.PROP_ITERS):
                risk = np.where(linked, (1 - authors.PROP_DAMP) * base
                                + authors.PROP_DAMP * (near @ risk) / np.where(linked, total, 1), base)
        up = down = 0.0
        for _, kind, word in found if weights else ():
            weight, place = weights.get(word, 0.0), index[word]
            up += weight * (risk[place] if risk is not None and known[place] else rate)
            down += weight
            typed[i, KINDS.index(kind)] += weight
        prior[i] = up / down if down else rate
    return hashed, prior, typed
