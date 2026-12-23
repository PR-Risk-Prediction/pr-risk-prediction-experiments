"""Joern, run in batches on the head versions of changed Java files, with a cache of what export.sc writes.

Each batch is a temporary folder <pr>/<file index>/<file name> per file, so Joern's file names say which PR and which
file node a method belongs to. Copies of one class from different PRs stay apart: Joern keeps a method per file.

The cache lives beside the corpus export (data/<dataset>/joern-cache/<Joern version>-<script digest>/), outside any
build folder, so a build that stops keeps what Joern has done. Each PR's entry starts with a digest of what Joern read
(file names, head blobs, changed lines), and an entry that no longer matches is made again.
"""

import gzip
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "export.sc")
HEAP = "6g"
# Joern's warning when its control-flow graph of a method looks wrong to it (seen with try and catch)
INVALID_CFG = re.compile(r"CdgPass: Found CDG edge starting at BLOCK node.*?Method: (.*?) number of outgoing")


def joern_version(home):
    lib = os.path.join(home, "lib")
    for name in sorted(os.listdir(lib)) if os.path.isdir(lib) else []:
        if name.startswith("io.joern.joern-cli-") and name.endswith(".jar"):
            return name[len("io.joern.joern-cli-"):-len(".jar")]
    raise SystemExit(f"{home} is not a joern-cli folder: it has no lib/io.joern.joern-cli-<version>.jar. "
                     "Set JOERN_HOME ([env_vars] in local.toml).")


def script_digest():
    with open(SCRIPT, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:12]


def cache_folder(export_dir, home):
    return os.path.join(os.path.dirname(os.path.abspath(export_dir)), "joern-cache",
                        f"{joern_version(home)}-{script_digest()}")


def input_digest(files):
    """files: [(file index, path, head blob id, changed head lines)]."""
    text = "\n".join(f"{i}\t{path}\t{blob}\t{','.join(map(str, sorted(lines)))}" for i, path, blob, lines in files)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def cache_path(folder, key):
    repo, _, pr = key.partition("#")
    return os.path.join(folder, repo.replace("/", "_"), f"PR_{pr}.tsv.gz")


def cached(folder, key, digest):
    """The PR's rows of export.sc, or None when the cache has none for what Joern would read now."""
    path = cache_path(folder, key)
    if not os.path.isfile(path):
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        if f.readline().rstrip("\n") != "# " + digest:
            return None
        return f.read().splitlines()


def keep(folder, key, digest, rows):
    path = cache_path(folder, key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    partial = path + ".partial"
    with gzip.open(partial, "wt", encoding="utf-8") as f:
        f.write("# " + digest + "\n")
        for row in rows:
            f.write(row + "\n")
    os.replace(partial, path)


def joern_name(key, index, path):
    """The name Joern gives a file of the batch: <pr>/<file index>/<file name>."""
    return f"{key.partition('#')[2]}/{index}/{os.path.basename(path)}"


def run(command, cwd, env, log):
    with open(log, "a", encoding="utf-8") as f:
        f.write("$ " + " ".join(command) + "\n")
        f.flush()
        done = subprocess.run(command, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if done.returncode:
        with open(log, encoding="utf-8", errors="replace") as f:
            text = f.read()
        kept = os.path.join(os.path.dirname(os.path.dirname(cwd)), f"joern-failed-{os.path.basename(cwd)}.log")
        shutil.copyfile(log, kept)
        errors = [line for line in text.splitlines() if "rror" in line or "xception" in line][:15]
        raise RuntimeError(f"{os.path.basename(command[0])} failed with exit code {done.returncode}. The whole log is "
                           f"{kept}. Its errors:\n" + "\n".join(line[:400] for line in errors))


def run_batch(batch, home, java_home, work):
    """
    Joern on one batch. batch: [(key, [(file index, path, head bytes, changed head lines)])]. Returns {key: rows of
    export.sc}, a key with no exported method getting [], and the methods Joern warned had an invalid control-flow
    graph. The temporary folder is deleted afterwards.
    """
    root = tempfile.mkdtemp(prefix="joern-", dir=work)
    try:
        owners, changed = {}, []
        for key, files in batch:
            for index, path, head, lines in files:
                name = joern_name(key, index, path)
                target = os.path.join(root, "src", *name.split("/"))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "wb") as f:
                    f.write(head)
                owners[name] = key
                changed.append(f"{name}\t{','.join(map(str, sorted(lines)))}")
        with open(os.path.join(root, "changed.tsv"), "w", encoding="utf-8") as f:
            f.write("\n".join(changed) + "\n")
        env = dict(os.environ)
        if java_home:
            env["JAVA_HOME"] = java_home
            env["PATH"] = os.path.join(java_home, "bin") + os.pathsep + env.get("PATH", "")
        log = os.path.join(root, "joern.log")
        run([os.path.join(home, "joern-parse"), f"-J-Xmx{HEAP}", "src", "--output", "cpg.bin"], root, env, log)
        run([os.path.join(home, "joern"), f"-J-Xmx{HEAP}", "--script", SCRIPT, "--param", "cpgFile=cpg.bin",
             "--param", "changedFile=changed.tsv", "--param", "outFile=out.tsv"], root, env, log)
        found = {key: [] for key, _ in batch}
        current = None
        with open(os.path.join(root, "out.tsv"), encoding="utf-8") as f:
            for row in f:
                row = row.rstrip("\n")
                if row.startswith("M\t"):
                    current = owners.get(row.split("\t")[2])
                if current is not None:
                    found[current].append(row)
        with open(log, encoding="utf-8", errors="replace") as f:
            warned = set(INVALID_CFG.findall(f.read()))
        return found, warned
    finally:
        shutil.rmtree(root, ignore_errors=True)


def batches(jobs, files_per_batch):
    """Group PRs so that a batch holds about files_per_batch files. A PR is never split."""
    group, count = [], 0
    for key, files in jobs:
        if group and count + len(files) > files_per_batch:
            yield group
            group, count = [], 0
        group.append((key, files))
        count += len(files)
    if group:
        yield group


def elapsed(started):
    return f"{time.time() - started:.0f} s"
