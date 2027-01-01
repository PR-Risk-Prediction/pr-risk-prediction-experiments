"""The project context of a commit that leaves some of its files alone.

The project context (T in the paper) says what happened before to the files of a commit, to the files they import or
that import them and to the rest of their folders, and how central the files are. A changed line moves none of it. An
edit that puts a whole file back does, because the commit then touches fewer files. row() gives the context for the
files that are left, as it was at the commit's own moment.

The rules are the authors' (global_context.build_tiers, run_tgc_pilot.build_features and
run_kg_topology.snapshot_features), for one commit instead of the whole history. For a commit's own files the row is
the one the run was scored with.
"""
import pickle
from functools import lru_cache

import numpy as np

# The files themselves, those that import them, those that they import, and the rest of their folders.
GROUPS = ("T0", "T1_dep", "T1_dry", "TP")


class Surroundings:
    def __init__(self, project, imported):
        with open(project.out / "global_context" / "tiers.pkl", "rb") as f:
            saved = pickle.load(f)
        self.project, self.imported = project, [{"src": a, "dst": b} for a, b in imported]
        self.commits, self.groups, self.touched = saved["commits"], saved["tiers"], saved["touched"]
        self.place = {c["id"]: k for k, c in enumerate(self.commits)}

    def row(self, i, files):
        """The context columns of commit i if it touched only these files."""
        from global_context import build_tiers
        name = self.project.cids[i]
        k, at = self.place[name], i - self.project.begin
        groups = build_tiers([self.commits[k]], {**self.touched, name: sorted(set(files))}, self.imported)[name] or {}
        sizes = [len(groups.get(group, ())) for group in GROUPS]
        past, now = self._past(k), float(self.commits[k]["ts"])
        raw = [value for group in GROUPS for value in past.summarise(groups.get(group, ()), now)]
        raw = np.array(raw + [np.log1p(size / max(sizes[0], 1)) for size in sizes[1:]], float)
        scaled = np.zeros_like(raw)
        if at > 30:                                                         # against the commits scored before it
            before = self.project.parts["context"][:at, :len(raw)]
            scaled = (raw - before.mean(0)) / np.sqrt(np.maximum(before.var(0), 1e-9))
        return np.concatenate([raw, scaled, self._position(k, groups.get("T0", ()))])

    @lru_cache(maxsize=2)                                                   # noqa: B019  (one reader lives all along)
    def _past(self, k):
        """What happened to every file before the commit at place k."""
        from run_tgc_pilot import PastState
        past = PastState()
        for commit in self.commits[:k]:
            files = (self.groups[commit["id"]] or {}).get("T0", ())
            past.observe(files, int(commit["buggy"]), float(commit["ts"]))
        return past

    def _position(self, k, files):
        from run_kg_topology import N_SNAPSHOTS
        starts = [int(len(self.commits) * s / N_SNAPSHOTS) for s in range(N_SNAPSHOTS)]
        place, central = self._central(max(start for start in starts if start <= k))
        rows = [place[f] for f in files if f in place] if central else []
        if not rows:
            return np.zeros(5)
        rank, back, core, used_by, uses = (central[x][rows].mean() for x in
                                           ("pagerank", "rev_pagerank", "kcore", "in_deg", "out_deg"))
        return np.array([np.log1p(rank * len(place)), np.log1p(back * len(place)), core, np.log1p(used_by),
                         np.log1p(uses)])

    @lru_cache(maxsize=2)                                                   # noqa: B019
    def _central(self, start):
        """({file: its number}, how central every file is) by the import links that commits before start showed."""
        from kg_topology_methods import architectural_position, build_file_graph
        links = {}
        for commit in self.commits[:start]:
            groups = self.groups[commit["id"]] or {}
            for file in groups.get("T0", ()):
                links.update(dict.fromkeys((other, file) for other in groups["T1_dep"]))
                links.update(dict.fromkeys((file, other) for other in groups["T1_dry"]))
        files = sorted({f for groups in self.groups.values() if groups for g in GROUPS[:3] for f in groups[g]})
        graph, place = build_file_graph(list(links), files)
        return place, architectural_position(graph) if links else None
