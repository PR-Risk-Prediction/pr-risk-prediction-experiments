"""Reproduce KG-Commit on the paper's eleven Apache projects, with the authors' own code (vendor/).

    python train.py links --work W --jobs 20               read each commit's links from the projects' git clones
    python train.py score --work W --jobs 4                replay each project's commits and score them
    python train.py table --work W                         our scores beside the paper's

`links` saves what the model reads: each commit's files, author, kinds of code change and words, and which files import
which. It needs only git. With --graphs G --neo4j N it takes all but the text from the authors' ready-made graphs, one
project at a time. `score` needs only the saved links. Both skip what is done already. --projects picks some projects.

W is the folder the authors' code expects around itself: data/apachejit/projects/ with the label files
(datasets/apachejit) and repos/apache/<project> with a clone of each project. The code is copied there and run from the
copy, because it writes next to itself.
"""
import argparse
import csv
import json
import os
import pickle
import secrets
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import changes
import imports
import words

HERE = Path(__file__).resolve().parent
PAPER = json.loads((HERE / "paper.json").read_text(encoding="utf-8"))
PROJECTS = list(PAPER["projects"])                      # smallest first
LAYERS = ("core", "ast", "cfg", "dfg", "pdg", "final")  # final: files, authors, kinds of change and words


# --------------------------------------------------------------------------- the folder the authors' code runs in
def set_up(work):
    """Copy vendor/ into the work folder and write its settings: paths and the database password."""
    code = work / "kg-commit"
    shutil.copytree(HERE / "vendor", code, dirs_exist_ok=True)
    secret = work / "neo4j-password"
    if not secret.exists():
        secret.touch(mode=0o600)
        secret.write_text(secrets.token_urlsafe(24), encoding="utf-8")
    lines = ["neo4j:", "  uri: bolt://localhost:7687", "  user: neo4j", f"  password: {secret.read_text().strip()}",
             "projects:"]
    for p in PROJECTS:
        table = f"data/apachejit/projects/apache_{p}"
        lines += [f"  {p}:", f"    project_key: apache/{p}", f"    repo_subpath: repos/apache/{p}",
                  '    base_commit: ""', f"    label_csv: {table}.csv", f"    diff_csv: {table}_diff.csv",
                  f"    output_namespace: {p}"]
    settings = code / "config" / "projects.yaml"
    settings.touch(mode=0o600)
    settings.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return code


def child(step, project, work, threads, jobs=1):
    """Run one step for one project in its own process, because the authors' code picks its project on import."""
    # Python orders sets of words differently on every start, and the authors' differ reads modifiers from sets. A fixed
    # hash seed gives the same counts every time.
    env = dict(os.environ, KGC_PROJECT=project, MPLBACKEND="Agg", PYTHONWARNINGS="ignore", PYTHONUNBUFFERED="1",
               PYTHONHASHSEED="0",
               **{k: str(threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    log = work / "outputs" / project / f"{step.strip('_')}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(log, "w", encoding="utf-8") as f:
        command = [sys.executable, str(HERE / "train.py"), step, "--work", str(work), "--projects", project,
                   "--jobs", str(jobs)]
        code = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"{time.strftime('%H:%M:%S')} {project}: {step.strip('_')} " +
          (f"done in {time.time() - start:.0f} s" if code == 0 else f"FAILED, see {log}"), flush=True)
    return code == 0


def authors(work, project=None):
    """Make the authors' modules importable in this process. They read their project's settings on import."""
    code = work / "kg-commit"
    if project:
        os.environ["KGC_PROJECT"] = project
    os.chdir(code)
    sys.path[:0] = [str(code), str(code / "inference")]
    import _kgc_paths  # noqa: F401
    from config.project_config import OUT
    return OUT


# --------------------------------------------------------------------------- Neo4j
class Neo4j:
    """Our own Neo4j, from its unpacked download. It listens on this machine only."""

    SETTINGS = {"server.default_listen_address": "localhost", "server.memory.heap.initial_size": "2g",
                "server.memory.heap.max_size": "6g", "server.memory.pagecache.size": "6g",
                "dbms.usage_report.enabled": "false"}

    def __init__(self, home, java, password):
        self.home, self.password = Path(home), password
        self.env = dict(os.environ, **({"JAVA_HOME": str(java)} if java else {}))
        conf = self.home / "conf" / "neo4j.conf"
        text, mark = conf.read_text(encoding="utf-8"), "# --- set by cf-study/models/kg-commit/train.py"
        if mark not in text:
            ours = [f"{k}={v}" for k, v in self.SETTINGS.items()]
            conf.write_text("\n".join([text.rstrip(), "", mark, *ours]) + "\n", encoding="utf-8")
            self.run("neo4j-admin", "dbms", "set-initial-password", password)

    def run(self, tool, *args, check=True, **kwargs):
        command = [str(self.home / "bin" / tool), *args]
        done = subprocess.run(command, env=self.env, text=True, capture_output=True, **kwargs)
        if check and done.returncode:
            sys.exit(f"{tool} {args[0]} failed:\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}")
        return done

    def load(self, dump):
        """Replace the graph with the one in a dump, then start and wait until it answers."""
        self.stop()
        with open(dump, "rb") as f:
            self.run("neo4j-admin", "database", "load", "--from-stdin", "--overwrite-destination=true", "neo4j",
                     stdin=f)
        self.run("neo4j", "start")
        from neo4j import GraphDatabase
        with GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", self.password)) as driver:
            for _ in range(120):
                try:
                    return driver.execute_query("MATCH (n) RETURN count(n) AS n").records[0]["n"]
                except Exception as error:               # it is still starting
                    last = error
                    time.sleep(2)
        sys.exit(f"Neo4j did not answer: {last}")

    def stop(self):
        self.run("neo4j", "stop", check=False)


# --------------------------------------------------------------------------- the steps
def links_saved(work, project):
    out = work / "outputs" / project
    return (out / "links.pkl").exists() and (out / "global_context" / "tiers.pkl").exists()


def links(args):
    todo = [p for p in args.projects if not links_saved(args.work, p)]
    if not args.graphs:
        return all([child("_links", p, args.work, args.threads, args.jobs) for p in todo])
    database = Neo4j(args.neo4j, args.java, (args.work / "neo4j-password").read_text().strip())
    try:
        for p in todo:
            dump, start = args.graphs / f"{p}.dump", time.time()
            if not dump.exists():
                print(f"{p}: {dump} is not there, skipped", flush=True)
                continue
            nodes = database.load(dump)
            print(f"{time.strftime('%H:%M:%S')} {p}: loaded {nodes:,} nodes in {time.time() - start:.0f} s", flush=True)
            child("_graph", p, args.work, args.threads, args.jobs)
    finally:
        database.stop()
    return all(links_saved(args.work, p) for p in todo)


def save_links(out, loaded):
    """Save the links as the authors' two loaders return them, so their code finds them instead of a database."""
    commits, _, _, files, devs, tokens, _ = loaded
    with open(out / "kg_stream_cache.pkl", "wb") as f:     # online_jit.py looks for this file before it asks Neo4j
        pickle.dump((commits, tokens["ast"], files, devs), f)
    with open(out / "links.pkl", "wb") as f:               # last, because this file says that the step is done
        pickle.dump(loaded, f)


def save_words(out, code, clone, cids, jobs):
    """Read the commits' words, save what the text part needs, and return each commit's word links."""
    linked, spoken = words.read_words(code, words.commit_texts(clone, cids), jobs)
    with open(out / "cstg_polarity_docs.pkl", "wb") as f:  # cstg_online_features.py looks for this file
        pickle.dump(dict(zip(cids, spoken, strict=True)), f)
    return linked


def save_context(out, commits, files, imported):
    """Save the files around each commit in the form of the authors' global_context.py: tiers.pkl."""
    import global_context
    order = sorted(commits, key=lambda c: (commits[c]["ts"], c))
    stream = [{"id": c, "ts": commits[c]["ts"], "buggy": commits[c]["buggy"]} for c in order]
    touched = {c: sorted(set(files[c])) for c in order}
    tiers = global_context.build_tiers(stream, touched, [{"src": a, "dst": b} for a, b in imported])
    (out / "global_context").mkdir(exist_ok=True)
    with open(out / "global_context" / "tiers.pkl", "wb") as f:
        pickle.dump({"commits": stream, "tiers": tiers, "touched": touched, "n_import_edges": len(imported)}, f)
    print(f"{len(imported):,} import links", flush=True)


def links_from_git(work, project, jobs):
    """Inside a child process: compute the links from the project's clone."""
    out = authors(work)
    import numpy as np
    from advanced_infer import METRICS
    from config.project_config import CSV_PATH, REPO_PATH
    from kg_commit.knowledge.dataloader import CommitDataLoader
    with open(CSV_PATH, encoding="utf-8", newline="") as f:
        labels = {row["commit_id"]: row for row in csv.DictReader(f)}
    commits, files, devs = {}, {}, {}
    for c in CommitDataLoader({project: str(REPO_PATH)}).fetch_all_commits_fast(project, only_commits=list(labels)):
        row, name = labels[c["commit_id"]], c["commit_id"]
        commits[name] = {"ts": int(row["author_date"]), "buggy": int(row["buggy"] == "True"), "message": c["message"],
                         **{m: float(row[m]) for m in METRICS}}
        files[name] = c["files_modified_list"] + c["files_added_list"] + c["files_deleted_list"]
        devs[name] = c["author_email"]
    cids = sorted(commits, key=lambda c: commits[c]["ts"])
    print(f"{len(cids)} of {len(labels)} labelled commits touch Java files", flush=True)

    code = work / "kg-commit"
    base = changes.starting_snapshot(REPO_PATH, sorted(labels, key=lambda c: labels[c]["author_date"]))
    order = sorted(commits, key=lambda c: (commits[c]["ts"], c))
    save_context(out, commits, files, imports.project_imports(REPO_PATH, order, base))
    if (out / "links.pkl").exists():                       # only the files around each commit were missing
        return
    counted = changes.project_changes(code, REPO_PATH, order, base, jobs)
    print(f"{sum(sum(c.values()) for c in counted.values()):,} code changes, starting from {base}", flush=True)

    linked = save_words(out, code, REPO_PATH, cids, jobs)
    tokens = {"ast": {c: list(n.items()) for c, n in counted.items()}}
    save_links(out, (commits, cids, np.array([commits[c]["buggy"] for c in cids]), files, devs, tokens,
                     dict(zip(cids, linked, strict=True))))


def links_from_graph(work, jobs):
    """Inside a child process: read the loaded graph with the authors' own queries. The text part still needs git."""
    out = authors(work)
    import global_context
    import run_final_experiments as rfe
    from config.project_config import REPO_PATH
    loaded = rfe.load_all()
    global_context.main()                                  # writes global_context/tiers.pkl
    save_words(out, work / "kg-commit", REPO_PATH, loaded[1], jobs)
    save_links(out, loaded)


def score(args):
    todo = [p for p in args.projects if not (args.work / "outputs" / p / "scores.csv").exists()]
    for p in [p for p in todo if not links_saved(args.work, p)]:
        print(f"{p}: no saved links, run the links step first")
        todo.remove(p)
    todo.sort(key=PROJECTS.index, reverse=True)            # the biggest first, so that no core waits at the end
    with ThreadPoolExecutor(args.jobs) as pool:
        return all(list(pool.map(lambda p: child("_score", p, args.work, args.threads), todo)))


def link_scores(graph, y, start, block):
    """RN and PPR, the two link scores of the paper's final model, replayed block by block."""
    import kg_methods
    import numpy as np
    incidence, walk, n, _, size, _ = graph
    found = {m: np.full(n, np.nan) for m in ("RN", "PPR")}
    for i in range(start, n, block):
        now, past = np.arange(i, min(n, i + block)), np.arange(i)
        found["RN"][now] = kg_methods.rn_scores(incidence, y, past, now)
        buggy, clean = (kg_methods._ppr(walk, list(past[y[past] == v]), size)[now] for v in (1, 0))
        found["PPR"][now] = buggy / (buggy + clean + 1e-12)
    return found


def context_features(tiers, cids):
    """T, the project context: run_final_config.build's features for the scored commits."""
    import numpy as np
    from run_kg_topology import snapshot_features
    from run_tgc_pilot import build_features
    raw, _, order = build_features(tiers, ["T0", "T1_dep", "T1_dry", "TP"])
    place = {c: i for i, c in enumerate(order)}
    chosen = [place[c] for c in cids]
    raw = raw[chosen]
    scaled, mean, var = np.zeros_like(raw), np.zeros(raw.shape[1]), np.ones(raw.shape[1])
    for i, row in enumerate(raw):                          # against the commits seen so far
        if i > 30:
            scaled[i] = (row - mean) / np.sqrt(np.maximum(var, 1e-9))
        step = row - mean
        mean = mean + step / (i + 1)
        var = var + (step * (row - mean) - var) / (i + 1)
    return np.column_stack([raw, scaled, snapshot_features(tiers, order)["M1_position"][chosen]])


def replay(work, project):
    """Inside a child process: score a project's commits in time order with the paper's final model."""
    out = authors(work)
    import cstg_consistency
    import numpy as np
    import run_final_config
    import run_final_experiments as rfe
    import run_final_fusion as rff
    import scipy.sparse as sp
    from moment import SWITCH, steady_models
    from online_jit import final_metrics, online_decisions
    from protocol import BLOCK, GAP, WARMUP_FRAC, init_window
    steady_models()
    with open(out / "links.pkl", "rb") as f:
        commits, cids, y, files, devs, tokens, linked = pickle.load(f)
    with open(out / "cstg_polarity_docs.pkl", "rb") as f:
        spoken = pickle.load(f)
    with open(out / "global_context" / "tiers.pkl", "rb") as f:
        tiers = pickle.load(f)
    n, start = len(cids), int(len(cids) * WARMUP_FRAC)
    first = init_window(y, start)                          # scoring starts at start + first
    results = {"commits": n, "scoring_starts_at": start + first}

    def measure(scores, labels):
        found = final_metrics(labels, np.clip(scores, 0, 1), gap=GAP)
        return [round(float(found[k]), 4) for k in ("Macro_F1", "G_Mean", "AUC")]

    results["links"] = {}
    for layer in [g for g in LAYERS if g in ("core", "final") or tokens.get(g)]:
        parts = link_scores(rfe.build_graph(layer, cids, files, devs, tokens, linked), y, start, BLOCK)
        joined = rff.eval_subset(parts, ["RN", "PPR"], y, start, n, init=first)[2]
        results["links"][layer] = measure(joined, y[start + first:])
        print(layer, results["links"][layer], flush=True)

    spoken = [spoken[c] for c in cids]
    past = words.PastWords(spoken, y)
    hashed, prior, typed = words.text_features(spoken, y, past)
    consistent, _ = cstg_consistency.build(commits, tokens["ast"], files, cids)
    text = sp.hstack([sp.csr_matrix(np.column_stack([prior, typed, consistent])), hashed]).tocsr()
    parts["G"] = rff.channel_score(text, y, start, n, sparse=True)
    print("text scored", flush=True)
    vocabulary = words.Vocabulary(spoken)                  # what the adapter needs to score an edited commit
    sp.save_npz(out / "text.npz", text)
    sp.save_npz(out / "words.npz", past.has)
    (out / "words.json").write_text(json.dumps({"words": list(past.index), "kind": vocabulary.kind,
                                                "idf": vocabulary.idf}), encoding="utf-8")

    # From here on only the commits that are scored. F for the first 200 of them, then F+G: the paper's S@200.
    labels = y[start + first:]
    f, fg = (np.asarray(rff.eval_subset(parts, used, y, start, n, init=first)[2], float)
             for used in (["RN", "PPR"], ["RN", "PPR", "G"]))
    switched = np.concatenate([f[:SWITCH], fg[SWITCH:]])
    context = context_features(tiers, cids[start + first:])
    again = int(len(labels) * WARMUP_FRAC)                 # the authors' last step starts up once more
    ready = again + init_window(labels, again)
    joined = np.nan_to_num(np.column_stack([switched, context]), nan=float(labels[:again].mean()), posinf=0.0,
                           neginf=0.0)
    full = np.nan_to_num(run_final_config.eval_stack(joined, labels, again, ready), nan=float(labels.mean()))
    cut = max(ready, SWITCH)
    full = np.clip(np.concatenate([f[:cut], full[cut:]]), 0, 1)
    for name, scores in (("F", f), ("F+G", fg), ("S@200", switched), ("full", full)):
        results[name] = measure(scores, labels)
    print(json.dumps(results), flush=True)
    np.savez(out / "parts.npz", y=y, start=start, first=first, context=context, f=f, fg=fg, full=full, **parts)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    flagged = online_decisions(full, labels, gap=GAP)
    with open(out / "scores.csv", "w", encoding="utf-8", newline="") as g:
        table = csv.writer(g, lineterminator="\n")
        table.writerow(["commit", "label", "links", "links_and_text", "full_model", "flagged"])
        table.writerows([c, int(a), *(f"{v:.6f}" for v in row), int(d)] for c, a, *row, d in
                        zip(cids[start + first:], labels, f, fg, full, flagged, strict=True))


def table(args):
    """Our scores beside the paper's, as Markdown."""
    import statistics
    rows, text = [], lambda v: " / ".join(f"{x:.3f}" for x in v)
    print("Macro-F1 / G-Mean / AUC, ours and the paper's\n")
    print("| Project | Links, files and authors | paper | Links, all | paper | Full model | paper |")
    print("|---|---|---|---|---|---|---|")
    for p in args.projects:
        path = args.work / "outputs" / p / "results.json"
        if path.exists():
            ours, paper = json.loads(path.read_text(encoding="utf-8")), PAPER["projects"][p]
            rows.append([ours["links"]["core"], paper["links"]["core"], ours["links"]["final"], paper["links"]["final"],
                         ours["full"], paper["full_model"]])
            print(f"| {p} | {' | '.join(map(text, rows[-1]))} |")
    if rows:
        means = [[statistics.mean(r[i][k] for r in rows) for k in range(3)] for i in range(6)]
        print(f"| **Mean of {len(rows)}** | {' | '.join(map(text, means))} |")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("links", "score", "table", "_links", "_graph", "_score"))
    parser.add_argument("--work", type=lambda p: Path(p).resolve(), required=True, help="the work folder")
    parser.add_argument("--projects", nargs="+", default=PROJECTS, choices=PROJECTS)
    parser.add_argument("--graphs", type=lambda p: Path(p).resolve(), help="links: read the .dump files in this folder")
    parser.add_argument("--neo4j", help="the unpacked Neo4j folder (2026.07 or newer)")
    parser.add_argument("--java", default=os.environ.get("JAVA_HOME"), help="a Java 21 folder (default: JAVA_HOME)")
    parser.add_argument("--jobs", type=int, default=2, help="links: processes. score: projects at a time")
    parser.add_argument("--threads", type=int, default=4, help="processor threads for each project")
    args = parser.parse_args(argv)
    if args.step == "_links":
        return links_from_git(args.work, args.projects[0], args.jobs)
    if args.step == "_graph":
        return links_from_graph(args.work, args.jobs)
    if args.step == "_score":
        return replay(args.work, args.projects[0])
    set_up(args.work)
    if bool(args.graphs) != bool(args.neo4j):
        parser.error("--graphs and --neo4j go together")
    sys.exit(0 if {"links": links, "score": score, "table": table}[args.step](args) else 1)


if __name__ == "__main__":
    main()
