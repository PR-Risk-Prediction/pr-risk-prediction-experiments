"""Adapter for our PR GNN, trained with PR_Risk_Main on version 6 graphs.

load() reloads a run folder with PR_Risk_Main's own TrainedRun, so every graph gets the run's
normalisation, token ids and dropped groups exactly as in training. Graphs are read and converted the
way graph_training/score_pr.py does it. The adapter runs in PR_Risk_Main's environment and finds its
code through PRRISK_MAIN, which cfstudy sets from local.toml.

Two kinds of run:
    S9          method and ast nodes, no text embeddings (Stage 2)
    E, E_kafka  the seniors' code-embedding model without the new nodes (Stage 3): every changed file
                embeds its own PR diff, so the code view below can edit it

Options (an experiment pair's options table):
    graph_dir         folder of PR_<number>.pkl, or a folder with one <owner>_<repo> sub-folder of them per
                      repository (default: the folder the run trained on, else <PRRISK_MAIN>/study/graphs/kafka_S9)
    repos_dir         folder of the clones, <repo>_repo, with the PR heads under refs/prrisk/pr/<n>
                      (default <PRRISK_MAIN>/repos). The code view reads each file's two sides from them
    db_name           the MongoDB database holding the PRs' ML_Features, where {name} is the repository name
                      (default "prism_{name}_test", the laptop corpus; "prrisk_{name}" for the whole dataset).
                      The text view reads each PR's title and description from it
    mongo_uri         default MONGO_URI, else mongodb://localhost:27017/
    device            "cpu" (default) or "cuda", for the GNN. CodeBERT uses the GPU when there is one
    max_batch_nodes   nodes per scoring batch (default 100000, the training limit)

The "graph" view:
    instance(key, "graph", detail="summary")  node counts per type, edge counts per relation and the
                                              changed files. detail="full" adds the edge lists of the
                                              relations info() declares editable (GRAPH_FAMILIES) and the
                                              feature units of each node type (feature_units below)
    predict(key, "graph", edit_sets)          edits {"op": "drop_edge", "relation": [src, rel, dst], "index": i}
                                              and {"op": "add_edge", "relation": [...], "endpoints": [i, j]}.
                                              The reverse edge goes with each, as a real relationship has
                                              both directions. {"op": "mask_feature", "node_type": t,
                                              "node": i, "unit": u} sets one input of one node to 0 in the
                                              model's input space: the training mean of a numeric column,
                                              or the encoding of empty text for an embedding
    locate(key, "graph", edits)               the method, ast and file nodes each edit touches, as
                                              1-based lines in their file (docs/contract.md)

The "code" view (runs with text embeddings only):
    instance(key, "code")                     each changed file's embedded text as CodeBERT tokens, each with
                                              its line kind, head-file line and columns, and whether a
                                              method may edit it (added and context lines, decision D6)
    predict(key, "code", edit_sets)           edits {"op": "replace", "file": i, "line": L, "start": a,
                                              "end": b, "text": t} on the PR's final file. The file's diff
                                              is made again from base to the edited head, cleaned and
                                              embedded by the seniors' encoder, and the model rescores it
    locate(key, "code", edits)                the head-file line of each edit

The "text" view (runs with text embeddings only), the PR's own text as the seniors' PR encoder embeds it:
the cleaned title, then the description, cut at 128 tokens:
    instance(key, "text")                     the cleaned title, the description, and the window's tokens,
                                              each with its field and characters in it
    predict(key, "text", edit_sets)           edits {"op": "replace", "field": "title" or "description",
                                              "start": a, "end": b, "text": t}. The text is embedded again by
                                              the seniors' encoder, which cleans the title as it always does
    locate(key, "text", edits)                nothing: the PR's text is not code

For in-process methods (masks and gradients), the handler also offers torch_model, graph_data(key),
forward(data) and soft_forward(data, edge_weights, feature_weights): see the adapter README.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

# CodeBERT is published with .bin weights only. Loading them makes transformers start a download of a
# converted copy in a thread that is not a daemon, and a stalled download keeps the process from exiting.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import codeview  # noqa: E402

NAME = "pr-hetero-gnn"
GRAPH_OPS = ("drop_edge", "add_edge", "mask_feature")
CODE_OPS = ("replace",)
TEXT_OPS = ("replace",)
FILE_SCOPE = "<file-scope>"       # the method node that holds a file's code outside its methods
# The graph view's editable relations, declared in info() the way explainers/ofs-obs reads them: each
# logical relationship once, with the store that holds its other direction. Method and ast relations are
# not edited: a run of the seniors' model drops them, and an S9 run's syntax tree is not a PR's choice.
GRAPH_FAMILIES = (
    {"relation": ["file", "modified_by", "commit"], "directed": False,
     "reverse": ["commit", "rev_modified_by", "file"]},
    {"relation": ["commit", "belongs_to", "pr"], "directed": False, "reverse": ["pr", "rev_belongs_to", "commit"]},
    {"relation": ["author", "authored", "commit"], "directed": False,
     "reverse": ["commit", "rev_authored", "author"]},
    {"relation": ["author", "created", "pr"], "directed": False, "reverse": ["pr", "rev_created", "author"]},
    {"relation": ["file", "relates_to", "file"], "directed": False, "storage": "mirrored"},
    {"relation": ["pr", "similar_to", "pr"], "directed": False, "storage": "mirrored"},
)


def declared_stores() -> list:
    """The edge stores of the editable relations, both directions, as "src,rel,dst" keys."""
    keys = []
    for family in GRAPH_FAMILIES:
        keys += [",".join(family["relation"])] + ([",".join(family["reverse"])] if "reverse" in family else [])
    return keys


EMBEDDING_CACHE = 4096            # embedded texts kept, so a search that revisits a text pays once

# The numeric inputs of each PR-level node type, in column order (PR_Risk_Main
# graph_building/node_encoders.py; the embedding encoders put the same numbers first). Their feature
# groups come from graph_training/feature_groups.py.
INPUT_NAMES = {
    "pr": ("total_churn", "num_commits", "test_inclusion", "test_churn", "test_files_count",
           "test_to_src_ratio", "src_churn", "src_files_count", "title_word_count",
           "description_word_count", "readability_cli", "technical_keyword_count", "bug_fix"),
    "commit": ("additions", "deletions", "total_changes", "position_in_pr", "days_since_pr_created",
               "files_changed", "files_added", "files_removed", "files_modified", "files_renamed"),
    "file": ("additions", "deletions", "is_test", "is_config", "is_source", "is_added", "is_modified",
             "is_removed", "is_renamed", "extension"),
    "author": ("prior_prs_in_project", "prior_buggy_prs", "prior_non_buggy_prs", "prior_bug_rate",
               "prior_avg_pr_size", "is_core_contributor", "is_first_pr", "commits_in_pr"),
}
# The text or code embedding after the numeric columns, one unit per node, and whether it is process
# (how the PR was written up) or code (the change itself).
EMBEDDING_UNITS = {"pr": ("text_embedding", "process"), "commit": ("message_embedding", "process"),
                   "file": ("code_embedding", "code")}


def _main_repo() -> Path:
    root = os.environ.get("PRRISK_MAIN")
    if not root:
        raise RuntimeError("PRRISK_MAIN is not set. Set [paths] pr_risk_main in local.toml.")
    return Path(root)


def _use_main_code(root: Path) -> None:
    """The import path score_pr.py runs with: its own folder first, the package folders after."""
    package = root / "HeterogeneousGraphBuilding"
    sys.path.insert(0, str(package / "graph_training"))
    for folder in (package, package / "graph_building"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))


def load(run, instances, options):
    return PRGraphModel(run, instances, options)


def relation_of(value) -> tuple:
    """A relation given as [src, rel, dst] or as "src,rel,dst"."""
    parts = value.split(",") if isinstance(value, str) else list(value)
    if len(parts) != 3:
        raise ValueError(f"a relation is [source type, relation, target type], not {value!r}")
    return tuple(parts)


def reverse_of(relation: tuple) -> tuple:
    src, rel, dst = relation
    return (dst, rel[4:], src) if rel.startswith("rev_") else (dst, "rev_" + rel, src)


def graph_path(graph_dir: Path, repo: str, pr: int) -> Path:
    """A PR's pickle: in the repository's own sub-folder when the folder has one, else in the folder itself."""
    folder = graph_dir / repo.replace("/", "_")
    return (folder if folder.is_dir() else graph_dir) / f"PR_{int(pr)}.pkl"


def repo_name(repo: str) -> str:
    return repo.split("/")[-1]


class PRGraphModel:
    def __init__(self, run, instances, options):
        root = _main_repo()
        _use_main_code(root)
        import numpy as np
        import torch
        from code_graph_data import build_info_of, code_graph_to_hetero_data
        from graph_schema import CODE_GRAPH_VERSION, NODE_WIDTHS, is_code_graph
        from score_pr import compare_builds
        from trained_run import TrainedRun

        self.np = np
        self.torch = torch
        self._to_data = code_graph_to_hetero_data
        self._is_code_graph = is_code_graph
        self._check_build = lambda graph: compare_builds(self.run_info, build_info_of(graph))
        if not run:
            raise ValueError("give the trained run folder (the pair's run in the experiment file)")
        self.run = TrainedRun(Path(run), torch.device(options.get("device", "cpu")))
        if self.run.record.get("graph_version") != CODE_GRAPH_VERSION:
            raise ValueError(f"{run} was not trained on version 6 graphs")
        self.run_info = self.run.record.get("build_info") or {}
        self.text_embeddings = bool(self.run_info.get("text_embeddings"))
        self.file_numeric = int(NODE_WIDTHS["file"])
        self.pr_numeric = int(NODE_WIDTHS["pr"])
        trained_on = Path(str(self.run.args.get("graph_dir") or ""))
        default_dir = trained_on if trained_on.is_dir() else root / "study" / "graphs" / "kafka_S9"
        self.graph_dir = Path(options.get("graph_dir") or default_dir)
        self.repos_dir = Path(options.get("repos_dir") or root / "repos")
        self.max_nodes = int(options.get("max_batch_nodes", 100_000))
        self.db_name = str(options.get("db_name") or "prism_{name}_test")
        self.mongo_uri = options.get("mongo_uri") or os.environ.get("MONGO_URI") or "mongodb://localhost:27017/"
        self._mongo = None
        self._texts = {}
        self.paths, self.repos = {}, {}
        with open(instances, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    repo = row.get("repo") or row["key"].split("#")[0]
                    self.paths[row["key"]] = graph_path(self.graph_dir, repo, row["pr"])
                    self.repos[row["key"]] = repo
        self._cache = {}
        self._code = {}
        self._clones = {}
        self._embedded = {}
        self._encoders = None
        self._parser = None
        self._errors = {}
        self._warned = False
        self._units = None                # feature_units(), the same for every graph of the run
        self._unit_index = {}

    # ----------------------------------------------------------------- the handler's methods
    def info(self):
        views = ["graph", "code", "text"] if self.text_embeddings else ["graph"]
        ops = {"graph": list(GRAPH_OPS),
               **({"code": list(CODE_OPS), "text": list(TEXT_OPS)} if self.text_embeddings else {})}
        return {"name": NAME, "views": views, "threshold": float(self.run.threshold),
                "run": str(self.run.path), "seed": self.run.seed, "dropped_groups": self.run.dropped,
                "graph_version": self.run.record.get("graph_version"), "graph_dir": str(self.graph_dir),
                "text_embeddings": self.text_embeddings, "code_commit": self.run_info.get("code_commit"),
                "edit_ops": sorted({op for view_ops in ops.values() for op in view_ops}), "view_ops": ops,
                "graph_domain": "typed_relations", "relations": [dict(f) for f in GRAPH_FAMILIES],
                "code_window": codeview.MAX_LENGTH}

    def keys(self):
        return [key for key, path in self.paths.items() if path.is_file()]

    def instance(self, key, view, detail="summary"):
        self._check_view(view)
        if view == "code":
            return self._code_instance(key)
        if view == "text":
            return self._text_instance(key)
        graph, data = self._prepared(key)
        shown = {
            "key": key,
            "nodes": {t: int(data[t].num_nodes) for t in data.node_types},
            "edges": {",".join(r): int(data[r].edge_index.size(1)) for r in data.edge_types},
            "files": list(graph["file"].get("filenames", [])),
        }
        if detail == "full":
            # The editable relations only, so that the edge lists and the declared domain match.
            stores = [r for r in data.edge_types if ",".join(r) in declared_stores()]
            shown["edges"] = {",".join(r): int(data[r].edge_index.size(1)) for r in stores}
            shown["edge_lists"] = {",".join(r): data[r].edge_index.t().tolist() for r in stores}
            shown["methods"] = list(graph["method"].get("names", []))
            shown["feature_units"] = self.feature_units(data)
        return shown

    def predict(self, key, view, edit_sets):
        self._check_view(view)
        graph, data = self._prepared(key)
        make = {"code": self._code_edited, "text": self._text_edited}.get(view, self._edited)
        per_batch = max(1, self.max_nodes // max(1, int(data.num_nodes)))
        scores = []
        for start in range(0, len(edit_sets), per_batch):
            batch = [make(key, graph, data, edits) for edits in edit_sets[start:start + per_batch]]
            scores += [float(p) for p in self.run.score(batch, batch_size=len(batch))]
        return scores

    def locate(self, key, view, edits):
        self._check_view(view)
        graph, data = self._prepared(key)
        found = []
        if view == "text":
            return found                      # the PR's text is not code: no location
        for edit in edits:
            if view == "code":
                index = self._file_index(graph, edit)
                places = [{"file": graph["file"]["filenames"][index], "start_line": int(edit["line"]),
                           "end_line": int(edit["line"]), "side": "after", "node": "token"}]
            elif edit.get("op") == "mask_feature":
                node_type, node, _, _ = self._feature_columns(data, edit)
                places = [self._location(graph, node_type, node)]
            else:
                places = []
                for relation, src, dst in self._edge_ends(data, edit):
                    places += [self._location(graph, relation[0], src), self._location(graph, relation[2], dst)]
            for location in places:
                if location and location not in found:
                    found.append(location)
        return found

    def parses(self, key, view, edit_sets):
        """
        For each edit set of the code view, whether every edited Java file has no more syntax errors than the
        PR's own version of it (tree-sitter-java, as in Stage 2). None when the set edits no Java file.
        """
        if view != "code":
            raise ValueError("only the code view edits files that can be parsed")
        graph, _ = self._prepared(key)
        verdicts = []
        for edits in edit_sets:
            by_file = {}
            for edit in edits:
                by_file.setdefault(self._file_index(graph, edit), []).append(edit)
            verdict = None
            for index, file_edits in by_file.items():
                path = graph["file"]["filenames"][index]
                if not path.endswith(".java"):
                    continue
                head = self._sides(key, graph, index)[1]
                ok = self._syntax_errors(path, codeview.apply_edits(head, file_edits)) <= \
                    self._syntax_errors(path, head)
                verdict = ok if verdict is None else verdict and ok
            verdicts.append(verdict)
        return verdicts

    # ----------------------------------------------------------------- for in-process methods
    @property
    def torch_model(self):
        """The run's PyTorch model (HeteroGNN), in evaluation mode."""
        return self.run.model

    def graph_data(self, key):
        """A copy of the PR's graph as the model reads it (HeteroData, prepared as in training)."""
        return self._prepared(key)[1].clone()

    def forward(self, data):
        """The model's probability that the PR is defective, as a tensor that carries gradients."""
        from torch_geometric.data import Batch
        batch = Batch.from_data_list([data]).to(self.run.device)
        return self.torch.softmax(self.run.model(batch), dim=1)[:, 1]

    def soft_forward(self, data, edge_weights=None, feature_weights=None):
        """
        The model's probability under soft edits, as a tensor that carries gradients, for mask methods.

        edge_weights maps a relation, (src, rel, dst) or "src,rel,dst", to one weight in [0, 1] per edge of
        that store, in the order of data[relation].edge_index. The relation's mean then divides by the kept
        weight, sum(w * message) / max(sum(w), 1), so at every 0/1 mask a weight of 0 is the same as dropping
        the edge and a weight of 1 the same as keeping it. PyG's own mask would still divide by every edge.
        A method that removes relationships gives an edge and its reverse the same weight itself.

        feature_weights maps a node type to a [nodes, units] tensor in [0, 1] over feature_units(data) of
        that type. Each unit's columns are multiplied by its weight, so 0 is the same as mask_feature.
        """
        torch = self.torch
        from torch_geometric.data import Batch
        from torch_geometric.explain.algorithm.utils import clear_masks, set_hetero_masks
        from torch_geometric.nn.aggr import MeanAggregation
        from torch_geometric.utils import scatter

        if feature_weights:
            data = self._weighted_inputs(data, feature_weights)
        model = self.run.model
        batch = Batch.from_data_list([data]).to(self.run.device)
        if not edge_weights:
            return torch.softmax(model(batch), dim=1)[:, 1]
        weights = {}
        for relation, weight in edge_weights.items():
            relation = relation_of(relation)
            if relation not in data.edge_types:
                raise ValueError(f"this graph has no relation {list(relation)}")
            n = int(data[relation].edge_index.size(1))
            if tuple(weight.shape) != (n,):
                raise ValueError(f"{list(relation)} has {n} edges, so its weights need shape ({n},), "
                                 f"not {tuple(weight.shape)}")
            weights[relation] = weight.to(self.run.device)

        def reaverage(module, inputs, out):
            # PyG's mean divided the weighted messages by the edge count: divide by the kept weight instead.
            index, mask, size = inputs[0]["index"], module._edge_mask, out.size(0)
            count = scatter(torch.ones_like(mask), index, dim=0, dim_size=size, reduce="sum").clamp(min=1)
            kept = scatter(mask, index, dim=0, dim_size=size, reduce="sum").clamp(min=1)
            return out * (count / kept).unsqueeze(-1)

        handles = []
        try:
            set_hetero_masks(model, weights, {r: batch[r].edge_index for r in weights}, apply_sigmoid=False)
            for relation, conv in self._convs_of(model, weights):
                if not isinstance(conv.aggr_module, MeanAggregation):
                    raise ValueError(f"{list(relation)} aggregates with {type(conv.aggr_module).__name__}: "
                                     "soft_forward re-averages a mean only")
                handles.append(conv.register_aggregate_forward_hook(reaverage))
            return torch.softmax(model(batch), dim=1)[:, 1]
        finally:
            for handle in handles:
                handle.remove()
            clear_masks(model)

    def feature_units(self, data):
        """
        The inputs a method may mask, per PR-level node type: one unit per numeric column and one per whole
        text or code embedding, each with its columns [start, end), its feature group, and whether it is
        process or code (PR_Risk_Main's PROCESS_GROUPS against the rest). Groups the run dropped are left
        out, because their columns are 0 already. The same for every graph of a run.
        """
        if self._units is None:
            from feature_groups import GROUPS, NUMERIC_DIMS, PROCESS_GROUPS
            group_of = {(t, c): g for g, by_type in GROUPS.items() for t, cols in by_type.items() for c in cols}
            dropped = set(self.run.dropped)
            units = {}
            for node_type, names in INPUT_NAMES.items():
                if node_type not in data.node_types:
                    continue
                numeric = int(NUMERIC_DIMS[node_type])
                if len(names) != numeric:
                    raise RuntimeError(f"{node_type} has {numeric} numeric inputs in PR_Risk_Main, "
                                       f"but the adapter names {len(names)}")
                listed = []
                for column, name in enumerate(names):
                    group = group_of[(node_type, column)]
                    if group not in dropped:
                        listed.append({"unit": name, "start": column, "end": column + 1, "group": group,
                                       "kind": "process" if group in PROCESS_GROUPS else "code"})
                width = int(data[node_type].x.size(1))
                if width > numeric and node_type in EMBEDDING_UNITS and "embeddings" not in dropped:
                    name, kind = EMBEDDING_UNITS[node_type]
                    listed.append({"unit": name, "start": numeric, "end": width, "group": "embeddings",
                                   "kind": kind})
                units[node_type] = listed
            self._units = units
        return self._units

    # ----------------------------------------------------------------- internals: graphs
    def _check_view(self, view):
        if view not in self.info()["views"]:
            raise ValueError(f"this run offers the views {self.info()['views']}, not {view!r}")

    def _prepared(self, key):
        """The PR's graph dict and its prepared HeteroData, cached for the PR being explained."""
        if key in self._cache:
            return self._cache[key]
        path = self.paths.get(key)
        if path is None:
            raise KeyError(f"{key} is not in the dataset")
        if not path.is_file():
            raise FileNotFoundError(f"no graph for {key}: {path}")
        with open(path, "rb") as f:
            graph = pickle.load(f)
        if not self._is_code_graph(graph):
            raise ValueError(f"{path} is not a version 6 graph")
        warnings = self._check_build(graph)
        if warnings and not self._warned:
            print(f"{NAME}: the graphs and the run differ in: {warnings}", file=sys.stderr)
            self._warned = True
        data = self._to_data(graph)
        if data is None:
            raise ValueError(f"{key} has no changed files, so the model cannot score it")
        self.run.prepare([data])
        self._cache = {key: (graph, data)}
        return graph, data

    def _relation(self, data, edit):
        relation = relation_of(edit["relation"])
        if relation not in data.edge_types:
            raise ValueError(f"this graph has no relation {list(relation)}")
        return relation

    def _mirror(self, data, relation):
        """The relation that holds each edge's other direction."""
        other = reverse_of(relation)
        if other not in data.edge_types and relation[0] == relation[2]:
            other = relation              # a relation within one node type stores both directions
        return other if other in data.edge_types else None

    def _edge_ends(self, data, edit):
        """(relation, source node, target node) of the edges an edit drops or adds."""
        op = edit.get("op")
        relation = self._relation(data, edit)
        if op == "drop_edge":
            index = int(edit["index"])
            if not 0 <= index < data[relation].edge_index.size(1):
                raise ValueError(f"edge {index} is out of range for {list(relation)}")
            src, dst = (int(v) for v in data[relation].edge_index[:, index])
            return [(relation, src, dst)]
        if op == "add_edge":
            ends = edit.get("endpoints")
            if ends is None and "source" in edit:              # the form before the endpoints list
                ends = [edit["source"], edit["target"]]
            if not isinstance(ends, (list, tuple)) or len(ends) != 2:
                raise ValueError(f"an add_edge names its two endpoints, as \"endpoints\": [i, j], not {edit!r}")
            src, dst = int(ends[0]), int(ends[1])
            for node_type, node in ((relation[0], src), (relation[2], dst)):
                if not 0 <= node < int(data[node_type].num_nodes):
                    raise ValueError(f"there is no {node_type} node {node}")
            return [(relation, src, dst)]
        raise ValueError(f"unsupported edit {edit!r}. The graph view allows {list(GRAPH_OPS)}")

    def _drop_sets(self, data, edits):
        """The edge positions each store loses to the drop_edge edits, the reverse direction included."""
        drop = {}
        for edit in edits:
            if edit.get("op") != "drop_edge":
                continue
            [(relation, src, dst)] = self._edge_ends(data, edit)
            drop.setdefault(relation, set()).add(int(edit["index"]))
            other = self._mirror(data, relation)
            if other is not None:
                edges = data[other].edge_index
                matches = ((edges[0] == dst) & (edges[1] == src)).nonzero().flatten().tolist()
                drop.setdefault(other, set()).update(matches)
        return drop

    def _feature_columns(self, data, edit):
        """(node type, node, first column, end column) of a mask_feature edit."""
        node_type = str(edit.get("node_type"))
        units = {u["unit"]: u for u in self.feature_units(data).get(node_type, [])}
        if edit.get("unit") not in units:
            raise ValueError(f"{node_type} nodes have no maskable input {edit.get('unit')!r}. "
                             f"They have {sorted(units)}")
        node = int(edit["node"])
        if not 0 <= node < int(data[node_type].num_nodes):
            raise ValueError(f"there is no {node_type} node {node}")
        unit = units[edit["unit"]]
        return node_type, node, unit["start"], unit["end"]

    def _weighted_inputs(self, data, feature_weights):
        """A copy of data with each input unit's columns multiplied by its weight (a soft mask_feature)."""
        torch = self.torch
        copy = data.clone()
        units = self.feature_units(data)
        for node_type, weight in feature_weights.items():
            if node_type not in units:
                raise ValueError(f"{node_type} nodes have no maskable inputs")
            x = data[node_type].x
            if tuple(weight.shape) != (x.size(0), len(units[node_type])):
                raise ValueError(f"{node_type} weights need shape ({x.size(0)}, {len(units[node_type])}), "
                                 f"not {tuple(weight.shape)}")
            if node_type not in self._unit_index:
                index = torch.full((x.size(1),), -1, dtype=torch.long)
                for u, unit in enumerate(units[node_type]):
                    index[unit["start"]:unit["end"]] = u
                self._unit_index[node_type] = index
            index = self._unit_index[node_type]
            covered = index >= 0
            scale = torch.ones(x.shape, dtype=x.dtype)
            scale[:, covered] = weight[:, index[covered]].to(x.dtype)
            copy[node_type].x = x * scale
        return copy

    def _convs_of(self, model, relations):
        """(relation, message-passing layer) for every layer of the model that carries those relations."""
        from torch_geometric.nn import MessagePassing
        found = []
        for module in model.modules():
            if isinstance(module, self.torch.nn.ModuleDict):
                for relation in relations:
                    key = relation if relation in module else "__".join(relation)
                    if key in module:
                        found += [(relation, m) for m in module[key].modules() if isinstance(m, MessagePassing)]
        return found

    def _edited(self, key, graph, data, edits):
        """A copy of the prepared graph with the edges dropped and added and the inputs masked. No edits:
        the graph itself."""
        if not edits:
            return data
        torch = self.torch
        for edit in edits:
            if edit.get("op") not in GRAPH_OPS:
                raise ValueError(f"unsupported edit {edit!r}. The graph view allows {list(GRAPH_OPS)}")
        drop, add, masked = self._drop_sets(data, edits), {}, []
        for edit in edits:
            if edit["op"] == "mask_feature":
                masked.append(self._feature_columns(data, edit))
                continue
            if edit["op"] != "add_edge":
                continue
            [(relation, src, dst)] = self._edge_ends(data, edit)
            other = self._mirror(data, relation)
            edges = data[relation].edge_index
            if bool(((edges[0] == src) & (edges[1] == dst)).any()):
                raise ValueError(f"{list(relation)} already joins {src} and {dst}")
            add.setdefault(relation, []).append((src, dst))
            if other is not None and (other != relation or src != dst):
                add.setdefault(other, []).append((dst, src))
        copy = data.clone()
        for relation in set(drop) | set(add):
            store = copy[relation]
            n = store.edge_index.size(1)
            keep = torch.ones(n, dtype=torch.bool)
            keep[sorted(drop.get(relation, ()))] = False
            extra = [name for name, value in store.items() if name != "edge_index"
                     and torch.is_tensor(value) and value.dim() > 0 and value.size(0) == n]
            if add.get(relation) and extra:
                raise ValueError(f"{list(relation)} has per-edge values {extra}, so an edge cannot be added")
            for name in extra:
                store[name] = store[name][keep]
            edge_index = store.edge_index[:, keep]
            if add.get(relation):
                new = torch.tensor(add[relation], dtype=edge_index.dtype, device=edge_index.device).t()
                edge_index = torch.cat([edge_index, new], dim=1)
            store.edge_index = edge_index
        for node_type, node, start, end in masked:
            copy[node_type].x[node, start:end] = 0      # the clone owns its tensors
        return copy

    @staticmethod
    def _location(graph, node_type, node):
        files = list(graph["file"].get("filenames", []))
        if node_type == "file":
            status = list(graph["file"].get("status", []))
            side = "before" if node < len(status) and status[node] == "removed" else "after"
            return {"file": files[node], "start_line": None, "end_line": None, "side": side, "node": "file"}
        if node_type not in ("method", "ast"):
            return None                       # a PR, commit or author node is not code
        store = graph[node_type]
        if node_type == "method" and list(store.get("names", []))[node:node + 1] == [FILE_SCOPE]:
            # The placeholder method for everything outside methods spans the whole file: no lines.
            return {"file": files[int(store["file_index"][node])], "start_line": None, "end_line": None,
                    "side": "after", "node": "file-scope"}
        after = store["span" if node_type == "method" else "after_span"][node]
        before = store["before_span"][node]
        span, side = (after, "after") if after[0] >= 0 else (before, "before")
        location = {"file": files[int(store["file_index"][node])], "start_line": None, "end_line": None,
                    "side": side, "node": node_type}
        if span[0] >= 0:
            location.update(start_line=int(span[0]), end_line=int(span[1]))
        return location

    # ----------------------------------------------------------------- internals: code
    def _seniors(self):
        """The seniors' encoder module, the cleaning, PR_Risk_Main's diff and the CodeBERT tokenizer."""
        if self._encoders is None:
            import node_encoders_with_embedding as encoders
            import pr_diff
            from text_embedding.clean_text import clean_code_patch, clean_pr_title
            _, tokenizer = encoders._get_codebert()
            self._encoders = {"encoders": encoders, "clean": clean_code_patch, "clean_title": clean_pr_title,
                              "diff": pr_diff, "tokenizer": tokenizer}
        return self._encoders

    def _clone(self, key):
        repo = self.repos[key]
        if repo not in self._clones:
            from ast_pipeline.source_provider import PRClone
            path = self.repos_dir / f"{repo_name(repo)}_repo"
            if not path.is_dir():
                raise FileNotFoundError(f"no clone of {repo} at {path}. Set repos_dir in the pair's options.")
            self._clones[repo] = PRClone(str(path))
        return self._clones[repo]

    def _file_index(self, graph, edit):
        index = int(edit["file"])
        if not 0 <= index < len(graph["file"]["filenames"]):
            raise ValueError(f"there is no file {index}")
        return index

    def _syntax_errors(self, path, text):
        """ERROR and MISSING nodes tree-sitter-java finds in a Java file's text."""
        if self._parser is None:
            from ast_pipeline.parse import JavaParser
            self._parser = JavaParser()
        cache_key = (path, text)
        if cache_key not in self._errors:
            if len(self._errors) >= EMBEDDING_CACHE:
                self._errors.clear()
            self._errors[cache_key] = self._parser.parse(text.encode("utf-8"), path).error_count
        return self._errors[cache_key]

    def _code_instance(self, key):
        graph, _ = self._prepared(key)
        seniors = self._seniors()
        files = []
        store = graph["file"]
        for index, path in enumerate(store["filenames"]):
            text = store["patch"][index]
            lines = codeview.window_lines(text, seniors["clean"]) if text else []
            tokens, cut = codeview.window_tokens(lines, seniors["tokenizer"]) if lines else ([], False)
            files.append({"file": index, "path": path, "old_path": store["old_paths"][index] or None,
                          "status": store["status"][index], "embedded": bool(text), "cut": cut,
                          "tokens": [t.as_dict() for t in tokens]})
        return {"key": key, "window": codeview.MAX_LENGTH, "files": files}

    def _sides(self, key, graph, index):
        """The file's base and head text, as the build read them, checked against the embedded diff."""
        cache_key = (key, index)
        if cache_key in self._code:
            return self._code[cache_key]
        store, build = graph["file"], graph["build"]
        status, path, old = store["status"][index], store["filenames"][index], store["old_paths"][index] or None
        if status == "removed":
            raise ValueError(f"{path} is removed by the PR, so its final version has nothing to edit")
        diff = self._seniors()["diff"]
        clone = self._clone(key)
        base = diff.decode(clone.file_at(build["base"], old or path) if status != "added" else None)
        head = diff.decode(clone.file_at(build["head"], path))
        if base is None or head is None:
            raise ValueError(f"{path} is binary, so it has no code to edit")
        if diff.embeddable(diff.file_diff(base, head)) != store["patch"][index]:
            raise ValueError(f"the clone's {path} differs from the text the graph embedded")
        self._code = {k: v for k, v in self._code.items() if k[0] == key}
        self._code[cache_key] = (base, head)
        return base, head

    def _embedding(self, text):
        if text not in self._embedded:
            if len(self._embedded) >= EMBEDDING_CACHE:
                self._embedded.clear()
            vector = self._seniors()["encoders"].get_code_embedding(text) if text else None
            self._embedded[text] = vector
        return self._embedded[text]

    def _code_edited(self, key, graph, data, edits):
        """The prepared graph with each edited file's diff made again and embedded. No edits: the graph itself."""
        if not edits:
            return data
        by_file = {}
        for edit in edits:
            if edit.get("op") not in CODE_OPS:
                raise ValueError(f"unsupported edit {edit!r}. The code view allows {list(CODE_OPS)}")
            by_file.setdefault(self._file_index(graph, edit), []).append(edit)
        diff = self._seniors()["diff"]
        x = self.np.array(graph["file"]["x"], dtype=self.np.float32, copy=True)
        for index, file_edits in by_file.items():
            base, head = self._sides(key, graph, index)
            text = diff.embeddable(diff.file_diff(base, codeview.apply_edits(head, file_edits)))
            vector = self._embedding(text)
            x[index, self.file_numeric:] = 0.0 if vector is None else vector
        edited = dict(graph)
        edited["file"] = {**graph["file"], "x": x}
        new = self._to_data(edited)
        self.run.prepare([new])
        return new

    # ----------------------------------------------------------------- internals: the PR's text
    def _text_sources(self, key, graph):
        """
        The PR's cleaned title and description, read from ML_Features the way the seniors' PR encoder reads
        them, and checked against the embedding the graph holds.
        """
        if key in self._texts:
            return self._texts[key]
        if int(graph["pr"]["num_nodes"]) != 1:
            raise ValueError(f"{key} has sibling PRs, so its own PR node is not the only one")
        seniors = self._seniors()
        if self._mongo is None:
            from pymongo import MongoClient
            self._mongo = MongoClient(self.mongo_uri)
        db_name = self.db_name.format(name=repo_name(self.repos[key]))
        collection = graph["build"]["config"]["collections"]["ml"]
        doc = self._mongo[db_name][collection].find_one(
            {"pr_number": int(graph["pr_number"])}, {"pr_title": 1, "title": 1, "pr_description": 1, "body": 1})
        if doc is None:
            raise ValueError(f"{key} is not in {db_name}.{collection}. Set db_name in the pair's options.")
        # The same two lines as the seniors' PRNodeEncoder, str() of a missing description included.
        title = str(doc.get("pr_title", doc.get("title", "")))
        description = str(doc.get("pr_description", doc.get("body", "")))
        stored = self.np.asarray(graph["pr"]["x"][0][self.pr_numeric:], dtype=self.np.float64)
        fresh = self.np.asarray(seniors["encoders"].get_pr_text_embedding(title, description), dtype=self.np.float64)
        gap = float(self.np.abs(fresh - stored).max())
        if gap > 1e-4:
            raise ValueError(f"the PR text in {db_name}.{collection} does not embed to the graph's "
                             f"(largest difference {gap:.1e}). Set db_name in the pair's options.")
        self._texts = {key: (seniors["clean_title"](title), description)}
        return self._texts[key]

    def _text_instance(self, key):
        graph, _ = self._prepared(key)
        title, description = self._text_sources(key, graph)
        tokens, cut = codeview.text_tokens(title, description, self._seniors()["tokenizer"])
        return {"key": key, "window": codeview.MAX_LENGTH, "title": title, "description": description,
                "cut": cut, "tokens": [t.as_dict() for t in tokens]}

    def _text_edited(self, key, graph, data, edits):
        """The prepared graph with the PR's text edited and embedded again. No edits: the graph itself."""
        if not edits:
            return data
        for edit in edits:
            if edit.get("op") not in TEXT_OPS:
                raise ValueError(f"unsupported edit {edit!r}. The text view allows {list(TEXT_OPS)}")
        title, description = codeview.apply_text_edits(*self._text_sources(key, graph), edits)
        cache_key = ("pr-text", title, description)
        if cache_key not in self._embedded:
            if len(self._embedded) >= EMBEDDING_CACHE:
                self._embedded.clear()
            self._embedded[cache_key] = self._seniors()["encoders"].get_pr_text_embedding(title, description)
        x = self.np.array(graph["pr"]["x"], dtype=self.np.float32, copy=True)
        x[0, self.pr_numeric:] = self._embedded[cache_key]
        edited = dict(graph)
        edited["pr"] = {**graph["pr"], "x": x}
        new = self._to_data(edited)
        self.run.prepare([new])
        return new

