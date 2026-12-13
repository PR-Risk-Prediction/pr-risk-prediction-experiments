"""The parts of our model's adapter that need no PyTorch. check.py covers the rest on a real run."""

import pytest

from cfstudy.config import STUDY
from cfstudy.protocol import load_api

api = load_api(str(STUDY / "models" / "pr-hetero-gnn" / "api.py"))
NO_SPAN = [-1, -1, -1, -1]
GRAPH = {
    "file": {"filenames": ["src/A.java", "src/Old.java"], "status": ["modified", "removed"]},
    "method": {"file_index": [0, 1, 0, 0], "names": ["A.run()", "Old.gone()", "A.odd()", "<file-scope>"],
               "span": [[10, 20, 0, 0], NO_SPAN, NO_SPAN, [1, 300, 0, 0]],
               "before_span": [[9, 19, 0, 0], [3, 8, 0, 0], NO_SPAN, [1, 290, 0, 0]]},
    "ast": {"file_index": [0], "after_span": [[12, 12, 0, 0]], "before_span": [NO_SPAN]},
}


def test_relations_and_their_reverses():
    assert api.relation_of(["file", "modified_by", "commit"]) == ("file", "modified_by", "commit")
    assert api.relation_of("ast,child_of,ast") == ("ast", "child_of", "ast")
    assert api.reverse_of(("file", "modified_by", "commit")) == ("commit", "rev_modified_by", "file")
    assert api.reverse_of(("method", "rev_in_method", "ast")) == ("ast", "in_method", "method")
    with pytest.raises(ValueError):
        api.relation_of(["file", "commit"])


def test_locations_prefer_the_new_code_and_fall_back_to_the_removed_code():
    where = api.PRGraphModel._location
    assert where(GRAPH, "method", 0) == {"file": "src/A.java", "start_line": 10, "end_line": 20,
                                         "side": "after", "node": "method"}
    assert where(GRAPH, "method", 1)["side"] == "before" and where(GRAPH, "method", 1)["start_line"] == 3
    assert where(GRAPH, "method", 2)["start_line"] is None              # a node with no span: file only
    assert where(GRAPH, "method", 3) == {"file": "src/A.java", "start_line": None, "end_line": None,
                                         "side": "after", "node": "file-scope"}   # the whole file is not a place
    assert where(GRAPH, "ast", 0)["start_line"] == 12
    assert where(GRAPH, "file", 1) == {"file": "src/Old.java", "start_line": None, "end_line": None,
                                       "side": "before", "node": "file"}
    assert where(GRAPH, "commit", 0) is None and where(GRAPH, "author", 0) is None


def test_a_pr_graph_is_found_in_its_repository_folder_when_there_is_one(tmp_path):
    (tmp_path / "apache_camel").mkdir()
    assert api.graph_path(tmp_path, "apache/camel", 12) == tmp_path / "apache_camel" / "PR_12.pkl"
    assert api.graph_path(tmp_path, "apache/kafka", 12) == tmp_path / "PR_12.pkl"     # one folder of one repository
    assert api.repo_name("apache/kafka") == "kafka"


def test_the_declared_graph_domain_is_one_ofs_obs_reads():
    import importlib.util
    import sys

    name = "ofs_obs_domain_under_test"
    spec = importlib.util.spec_from_file_location(name, STUDY / "explainers" / "ofs-obs" / "domain.py")
    domain = importlib.util.module_from_spec(spec)
    sys.modules[name] = domain                         # dataclasses look their module up there
    try:
        spec.loader.exec_module(domain)
        families = [dict(f) for f in api.GRAPH_FAMILIES]
        graph = {"nodes": {"pr": 1, "commit": 2, "file": 3, "author": 1}, "edge_lists": {}}
        universe = domain.CandidateUniverse.from_instance(graph, "typed_relations", families)
    finally:
        sys.modules.pop(name, None)
    # file-commit 3x2, commit-pr 2x1, author-commit 1x2, author-pr 1x1, file-file 3 pairs, one PR: no PR-PR pair
    assert len(universe) == 6 + 2 + 2 + 1 + 3 + 0
    stores = api.declared_stores()
    assert len(stores) == len(set(stores)) == 10


def test_feature_units_name_every_numeric_input_once():
    # PR_Risk_Main's NUMERIC_DIMS: the adapter's names must cover each node type's numeric block exactly.
    assert {t: len(names) for t, names in api.INPUT_NAMES.items()} == {"pr": 13, "commit": 10, "file": 10,
                                                                       "author": 8}
    for names in api.INPUT_NAMES.values():
        assert len(set(names)) == len(names)
    assert {t: kind for t, (_, kind) in api.EMBEDDING_UNITS.items()} == {"pr": "process", "commit": "process",
                                                                         "file": "code"}
    assert "mask_feature" in api.GRAPH_OPS and {"drop_edge", "add_edge"} <= set(api.GRAPH_OPS)
