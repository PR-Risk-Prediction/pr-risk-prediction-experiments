"""Fetch the authors' JITGNN code and their GumTree into upstream/ (ignored by git: the code has no licence).

    python -m cfstudy exec models/jitgnn -- python fetch_upstream.py

Five files at the newest commit of their repository, each checked against its git blob hash. GumTree is 55 MB.
"""
import hashlib
import urllib.request
from pathlib import Path

COMMIT = "170e3ad197a08ad5c7d7a4fa5153b9175d90cd3b"
URL = f"https://raw.githubusercontent.com/uw-swag/jit-bugpred/{COMMIT}/"
UPSTREAM = Path(__file__).resolve().parent / "upstream"
GUMTREE = UPSTREAM / "gumtree-3.0.0" / "lib" / "gumtree.jar"
FILES = {
    "src/models.py": "143d36c63d97f33bf55cd8df8c30dd6959909315",         # the model. Training and scoring use it
    "gumtree-3.0.0/lib/gumtree.jar": "0a9b64f926a7b36384e89f58b256876f56fce8c3",
    "src/datasets.py": "6c0e53c70f0fd4f33fefe5f4dcc6f3aa82d5042a",       # the other three are for check.py
    "src/gumtree.py": "2ca8b450570a0c489fc9c9d6207fc2cd33a06c9f",
    "notebooks/results.ipynb": "aa986d1b226d7a29ac62d5aa5804db824716af41",
}


def blob_hash(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main():
    for name, expected in FILES.items():
        path = UPSTREAM / name
        if path.is_file() and blob_hash(path.read_bytes()) == expected:
            continue
        print("fetching", name, flush=True)
        data = urllib.request.urlopen(URL + name, timeout=120).read()
        if blob_hash(data) != expected:
            raise SystemExit(f"{name} does not match commit {COMMIT}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print("JITGNN", COMMIT[:7], "is in", UPSTREAM)


if __name__ == "__main__":
    main()
