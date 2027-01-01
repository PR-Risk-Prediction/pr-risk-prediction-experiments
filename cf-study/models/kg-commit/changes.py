"""The kinds of code change in a commit, for example "added an IfStatement" three times, computed from git alone.

KG-Commit links every commit to the kinds of code change it makes. The authors compute them while they write the graph,
with one new Python process per file (vendor/build/build_online_kg.py, online_ast_diff.py). The same matching code runs
here inside one process and without a database, so a project takes minutes, and an edited file can be scored too.

As in the authors' build, a file is compared with its version at the last labelled commit that touched it, not with the
commit's parent. A new file counts as all added and a deleted one as all removed. A version that javalang cannot parse
is skipped, and the file keeps its last good version.
"""
import io
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path


class Differ:
    """The authors' differ as functions. Their script is cut at its own three steps: parse, match, print."""

    def __init__(self, code):
        sys.path[:0] = [str(code / "build")]
        import online_ast_diff
        parse, rest = online_ast_diff._WORKER.split("\nbp, bn, bc = build(sys.argv[1], sys.argv[3])\n")
        first = "ap, an, ac = build(sys.argv[2], sys.argv[3])\n"
        if not rest.startswith(first) or rest.count("\nprint(json.dumps({") != 1:
            raise RuntimeError("online_ast_diff.py is not the version this was written for")
        self.functions = {"open": lambda text, **_: io.StringIO(text)}      # build() opens its first argument
        exec(compile(parse, "online_ast_diff (parse)", "exec"), self.functions)
        self.match = compile(rest[len(first):rest.index("\nprint(json.dumps({")], "online_ast_diff (match)", "exec")

    def tree(self, source, path):
        """(root, nodes, children) of one version of a file, or None when javalang cannot parse it."""
        text = source.decode("utf-8", errors="replace").replace("\r\n", "\n")
        try:
            return self.functions["build"](text, path)
        except (Exception, RecursionError):                                 # the authors skip the file on any failure
            return None

    def compare(self, before, after):
        """Every change between two trees as (kind, tree, node id), or None when the matching fails.

        before is None for a new file, after is None for a deleted one.
        """
        if before is None or after is None:
            kind, tree = ("REMOVES", before) if after is None else ("ADDS", after)
            return [(f"{kind}:{node['ast_type']}", tree, n) for n, node in tree[1].items()]
        names = dict(self.functions, **dict(zip(("bp", "bn", "bc", "ap", "an", "ac"), (*before, *after), strict=True)))
        try:
            exec(self.match, names)
        except RecursionError:
            return None
        old, new = before[1], after[1]
        return [(f"ADDS:{new[n]['ast_type']}", after, n) for n in names["inserted"]] + \
               [(f"REMOVES:{old[n]['ast_type']}", before, n) for n in names["deleted"]] + \
               [(f"UPDATES:{old[b]['ast_type']}", after, a) for b, a, changed, _ in names["matched"] if changed] + \
               [(f"MOVES:{new[n]['ast_type']}", after, n) for n, _ in names["moved"]]


def count(found):
    return Counter(kind for kind, _, _ in found)


def line_of(tree, node):
    """The line of a node. Many have none of their own (a name, a modifier), so the nearest parent's counts."""
    nodes = tree[1]
    while node is not None and nodes[node]["line"] < 1:
        node = nodes[node]["parent_lid"]
    return nodes[node]["line"] if node is not None else None


# --------------------------------------------------------------------------- a project's history
def touched_java(clone, commit):
    """[(status, path)] of the Java files a commit changes against its first parent. A rename is a delete and an add."""
    git = ["git", "--no-optional-locks", "-C", str(clone)]
    if subprocess.run([*git, "rev-parse", "-q", "--verify", f"{commit}^1"], capture_output=True).returncode:
        listed = subprocess.run([*git, "ls-tree", "-r", "--name-only", commit], capture_output=True, check=True).stdout
        return [("A", p) for p in listed.decode("utf-8", "replace").splitlines() if p.endswith(".java")]
    out = subprocess.run([*git, "diff", "--name-status", "-M", f"{commit}^1", commit], capture_output=True, check=True)
    found = []
    for line in out.stdout.decode("utf-8", "replace").splitlines():
        status, *paths = line.split("\t")
        if status[0] == "R":
            found += [(s, p) for s, p in zip("DA", paths, strict=True) if p.endswith(".java")]
        elif status in ("A", "M", "D") and paths[0].endswith(".java"):
            found.append((status, paths[0]))
    return found


def touched_by_all(clone, commits, threads=16):
    """touched_java for many commits. Threads are enough, because git does the work."""
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(lambda commit: touched_java(clone, commit), commits))


def starting_snapshot(clone, commits, java_files=20):
    """The authors' starting point (find_base_commit.py): the first labelled commit with at least 20 Java files."""
    for commit in commits:
        git = ["git", "--no-optional-locks", "-C", str(clone), "ls-tree", "-r", "--name-only", commit]
        listed = subprocess.run(git, capture_output=True, check=True).stdout.splitlines()
        if sum(name.endswith(b".java") for name in listed) >= java_files:
            return commit
    return None


class Blobs:
    """Reads file versions from one long-running git process."""

    def __init__(self, clone):
        self.git = subprocess.Popen(["git", "--no-optional-locks", "-C", str(clone), "cat-file", "--batch"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def get(self, ref, path):
        self.git.stdin.write(f"{ref}:{path}\n".encode())
        self.git.stdin.flush()
        head = self.git.stdout.readline().split()
        if len(head) != 3 or head[1] != b"blob":
            return None
        data = self.git.stdout.read(int(head[2]))
        self.git.stdout.read(1)
        return data

    def close(self):
        self.git.stdin.close()
        self.git.wait()


def _start(code, clone):
    global DIFFER, BLOBS
    os.environ.setdefault("KGC_PROJECT", "zookeeper")
    sys.path[:0] = [str(code)]
    DIFFER, BLOBS = Differ(Path(code)), Blobs(clone)


def _follow(path, steps, base):
    """One file through time: [(commit, counts)] for the commits that change it."""
    tree, found = None, []
    if base:                                                                # tracked since the starting snapshot
        source = BLOBS.get(base, path)
        tree = DIFFER.tree(source, path) if source else None
    for commit, status in steps:
        if status == "D":
            if tree:
                found.append((commit, count(DIFFER.compare(tree, None))))
            tree = None
            continue
        if status == "M" and tree is None:                                  # first seen now: start from the parent
            source = BLOBS.get(f"{commit}^1", path)
            tree = DIFFER.tree(source, path) if source else None
            if tree is None:
                continue
        source = BLOBS.get(commit, path)
        after = DIFFER.tree(source, path) if source else None
        if after is None:
            continue
        made = DIFFER.compare(None if status == "A" else tree, after)
        if made is not None:
            found.append((commit, count(made)))
            tree = after
    return found


def state_before(differ, blobs, path, steps, base=None):
    """The tree a file is compared with at its next step: its last good version, or None when it has none.

    The same rules as _follow, but read backwards, so that usually one version is enough. steps are the file's
    earlier (commit, status), oldest first. base is the starting snapshot when the file is in it.
    """
    for commit, status in reversed(steps):
        if status == "D":
            return None
        source = blobs.get(commit, path)
        tree = differ.tree(source, path) if source else None
        if tree is not None:
            return tree
    source = blobs.get(base, path) if base else None
    return differ.tree(source, path) if source else None


def project_changes(code, clone, commits, base=None, jobs=4):
    """{commit: Counter of kinds of change} for commits in time order. base: the authors' starting snapshot, if any."""
    listed = touched_by_all(clone, commits)
    with ProcessPoolExecutor(jobs, initializer=_start, initargs=(str(code), str(clone))) as pool:
        known = set()
        if base:
            git = ["git", "--no-optional-locks", "-C", str(clone), "ls-tree", "-r", "--name-only", base]
            listing = subprocess.run(git, capture_output=True, check=True).stdout
            known = set(listing.decode("utf-8", "replace").splitlines())
        files = defaultdict(list)
        for commit, changed in zip(commits, listed, strict=True):
            for status, path in changed:
                files[path].append((commit, status))
        order = sorted(files, key=lambda p: -len(files[p]))                 # the busiest files first
        found = pool.map(_follow, order, [files[p] for p in order], [base if p in known else None for p in order])
        total = defaultdict(Counter)
        for steps in found:
            for commit, counts in steps:
                total[commit].update(counts)
    return dict(total)
