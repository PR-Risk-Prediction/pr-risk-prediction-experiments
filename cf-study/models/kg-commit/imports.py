"""Which Java file imports which, from git.

The authors' graphs have IMPORTS links between files, but no script of theirs makes them. This rule is ours, read off
two of their graphs. It finds 1,783 of Zookeeper's 1,859 links and 521 of Spark's 579, with 8 and 23 that they do not
have:

- each file counts with the imports of its last version (at a labelled commit), also when it is deleted later;
- only plain imports of one class: no static imports and no `import a.b.*`;
- a file's class name is what follows the first folder called java or scala: src/main/java/org/x/A.java is org.x.A;
- an import is a link when exactly one Java file of the project's whole history has that class name.

What it misses are imports that left a file again. Their graphs keep about a fifth of those, and we did not find out
which.
"""
import re
import subprocess
from collections import defaultdict

import changes

PLAIN = re.compile(rb"^[ \t]*import[ \t]+([\w.]+)[ \t]*;", re.M)
CLASS = re.compile(r"^(?:.*?/)??(?:java|scala)/(.+)\.java$")


def git_lines(clone, *args):
    git = ["git", "--no-optional-locks", "-c", "core.quotepath=off", "-C", str(clone), *args]
    return subprocess.run(git, capture_output=True, check=True).stdout.decode("utf-8", "replace").splitlines()


def class_name(path):
    found = CLASS.match(path)
    return found[1].replace("/", ".") if found else None


def project_imports(clone, commits, base=None):
    """[(file, imported file)] for the files that commits (in time order) or the starting snapshot touch."""
    known = git_lines(clone, "ls-tree", "-r", "--name-only", base) if base else []
    last = {path: base for path in known if path.endswith(".java")}
    for commit, touched in zip(commits, changes.touched_by_all(clone, commits), strict=True):
        last.update((path, commit) for status, path in touched if status != "D")
    history = git_lines(clone, "log", "--no-renames", "--name-only", "--format=", "--", "*.java")
    owners = defaultdict(list)
    for path in sorted(set(history) | set(last)):
        owners[class_name(path)].append(path)
    owners.pop(None, None)
    blobs, found = changes.Blobs(clone), []
    for path, commit in last.items():
        for name in sorted({name.decode() for name in PLAIN.findall(blobs.get(commit, path) or b"")}):
            if len(owners.get(name, ())) == 1 and owners[name][0] != path:
                found.append((path, owners[name][0]))
    return found
