"""Each file's own diff, embedded again with a longer CodeBERT window.

    params:
      source       a graph build with text embeddings, as "@<representation>"
      max_length   how many tokens of each diff CodeBERT reads, up to 512

The text is the one the graphs hold (graph["file"]["patch"]): the full diff of the file in the PR's real change,
cleaned by the seniors' clean_code_patch. Only the file nodes' embedding changes. Their numbers, the PR's text and
the commit messages stay as the source has them.

First the builder embeds some of the source's diffs with the source's own window. They must come out as the vectors
stored in the graphs, which shows that the text, the cleaning and the model are the same, and that only the window
will differ. Otherwise it stops before writing anything.
"""

import os
import time

import numpy as np

from mskit.embed import DIM, CodeBert, clean_code_patch
from mskit.graphs import GraphWriter, build_record, index_rows, load_graph, record_texts, source_graphs
from mskit.outputs import write_build, write_index
from mskit.spec import load

CHUNK = 200             # PRs embedded together, so that texts of similar length share a batch
CHECKED = 60            # the source's diffs embedded again before the build
TOLERANCE = 1e-5


def window_of(graph):
    """How many tokens of each file diff a graph's embeddings were made from."""
    texts = (graph.get("build") or {}).get("text_embeddings") or {}
    return texts.get("code_max_length") or texts.get("max_length")


def check_source(files, bert, clean):
    """Embed some of the source's diffs as the source did. Returns how many, and the largest difference."""
    keys = sorted(files)
    texts, stored, window = [], [], None
    for key in keys[:: max(1, len(keys) // CHECKED)]:
        graph = load_graph(files[key])
        window = window_of(graph)
        if not window:
            raise SystemExit(f"{files[key]} holds no text embeddings. The source must be a graph build that has them.")
        if len(graph["file"]["patch"]):
            texts.append(clean(graph["file"]["patch"][0] or ""))
            stored.append(np.asarray(graph["file"]["x"])[0, -DIM:])
    worst = float(np.abs(bert.embed(bert.tokens(texts, window)) - np.stack(stored)).max())
    if worst > TOLERANCE:
        raise SystemExit(f"the source's diffs do not embed to the vectors it stores (they differ by {worst:.1e}), so "
                         "more than the window would change. Were the graphs built by other code or another model?")
    return {"diffs": len(texts), "window": window, "largest_difference": worst}


def main():
    started = time.time()
    spec = load()
    source, window = spec.param("source"), int(spec.param("max_length", 512))
    if not source:
        raise SystemExit('params.source must name a graph build, for example source = "@graphs-128"')
    files, missing = source_graphs(source)
    record = build_record(source)
    clean = clean_code_patch(os.environ["PRRISK_MAIN"])
    bert = CodeBert()
    check = check_source(files, bert, clean)
    print(f"{check['diffs']} of the source's diffs embedded again at {check['window']} tokens: they differ by at most "
          f"{check['largest_difference']:.1e}. Embedding on {bert.device}.", flush=True)

    writer = GraphWriter(spec.out, "file-diff", note={"max_length": window})
    done, counts = [], {"diffs": 0, "blank": 0, "fill_the_window": 0}
    keys = sorted(files)
    for start in range(0, len(keys), CHUNK):
        chunk = [(key, load_graph(files[key])) for key in keys[start:start + CHUNK]]
        ids = bert.tokens([clean(patch or "") for _, graph in chunk for patch in graph["file"]["patch"]], window)
        vectors = bert.embed(ids)
        counts["diffs"] += len(ids)
        counts["blank"] += sum(1 for row in ids if not row)
        counts["fill_the_window"] += sum(1 for row in ids if len(row) == window)
        at = 0
        for key, graph in chunk:
            x = np.array(graph["file"]["x"], dtype=np.float32)
            if len(graph["file"]["patch"]) != len(x):
                raise SystemExit(f"{key}: {len(x)} file nodes but {len(graph['file']['patch'])} diffs")
            x[:, -DIM:] = vectors[at:at + len(x)]
            at += len(x)
            graph["file"]["x"] = x
            graph["build"] = record_texts(graph["build"], code_max_length=window)
            done.append(writer.write(key, graph))
        print(f"{len(done)} of {len(keys)} PRs, {counts['diffs']} diffs, {time.time() - started:.0f} s", flush=True)
    writer.record(record)
    write_build(spec.out, write_index(spec.out, index_rows(done, missing)), started,
                graphs=os.path.abspath(writer.folder), graph_builds=record.get("graph_builds"), max_length=window,
                source_check=check, texts=counts, device=str(bert.device))


if __name__ == "__main__":
    main()
