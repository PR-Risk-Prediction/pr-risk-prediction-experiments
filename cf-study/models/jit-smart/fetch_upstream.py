"""Fetch the authors' JIT-Smart code into upstream/ (ignored by git: it has no licence).

    python -m cfstudy exec models/jit-smart -- python fetch_upstream.py

Only the five files the model needs are fetched, at the commit of the paper's version. Each is checked
against its git blob hash.
"""
import hashlib
import urllib.request
from pathlib import Path

COMMIT = "06ed8a301764ad35f1183985293005324d842f28"
URL = "https://gitee.com/ecust-dp/jit-smart-backup/raw/" + COMMIT + "/"
UPSTREAM = Path(__file__).resolve().parent / "upstream"
FILES = {
    "JITSmart/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "JITSmart/concat/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "JITSmart/concat/model.py": "0ae56eb2d67fddf4ca29d62ae7ea537d1898eb52",
    "JITSmart/concat/run.py": "95deff84f9e285ffed851dadc59c24ab4f0ba5a6",
    "JITSmart/my_util.py": "e12a25d7695b5eab58aa4286366a3adc9d7a1ffb",
}


def blob_hash(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main():
    for name, expected in FILES.items():
        path = UPSTREAM / name
        if path.is_file() and blob_hash(path.read_bytes()) == expected:
            continue
        # An empty file needs no download.
        empty = blob_hash(b"") == expected
        data = b"" if empty else urllib.request.urlopen(URL + name, timeout=60).read()
        if blob_hash(data) != expected:
            raise SystemExit(f"{name} does not match commit {COMMIT}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print("JIT-Smart", COMMIT[:7], "is in", UPSTREAM)


if __name__ == "__main__":
    main()
