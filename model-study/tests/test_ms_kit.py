"""The kit: diff parsing, the export reader, the column tags and the code base."""

import os

import pytest

from ms_helpers import BASE, HEAD, make_export
from mskit import code, columns
from mskit.corpus import Export, numeric
from mskit.exporter import ranges, sample, split_patch

PATCH = b"""diff --git a/src/A.java b/src/B.java
similarity index 90%
rename from src/A.java
rename to src/B.java
index 1111111..2222222 100644
--- a/src/A.java
+++ b/src/B.java
@@ -2,4 +2,5 @@ class A {
   int f() {
-    return 1;
+    int x = 2;
+    return x;
   }
 }
@@ -10,0 +12,1 @@
+// end
diff --git a/old.txt b/old.txt
deleted file mode 100644
index 3333333..0000000
--- a/old.txt
+++ /dev/null
@@ -1,2 +0,0 @@
-one
--- two starts with dashes
diff --git a/lib.jar b/lib.jar
new file mode 100644
index 0000000..4444444
Binary files /dev/null and b/lib.jar differ
"""


def test_split_patch_reads_paths_and_changed_lines():
    files = {(old, new): (binary, b, h) for old, new, binary, b, h in split_patch(PATCH)}
    assert files[("src/A.java", "src/B.java")] == (False, [3], [3, 4, 12])
    assert files[("old.txt", None)] == (False, [1, 2], [])
    assert files[(None, "lib.jar")][0] is True


def test_header_paths_handle_spaces_and_renames():
    from mskit.exporter import header_paths
    spaced = "my dir/x b/y.java"
    assert header_paths(f"diff --git a/{spaced} b/{spaced}".encode()) == (spaced, spaced)
    assert header_paths(b"diff --git a/old.java b/new.java") == ("old.java", "new.java")


def test_ranges_join_consecutive_lines():
    assert ranges([5, 1, 2, 3, 7, 8]) == [[1, 3], [5, 5], [7, 8]]
    assert ranges([]) == []


def test_sample_spreads_over_time():
    rows = [{"pr": i} for i in range(100)]
    picked = sample(rows, 10)
    assert len(picked) == 10 and picked[0]["pr"] == 0 and picked[-1]["pr"] == 90
    assert sample(rows, None) == rows


def test_columns_tag_leaks():
    assert columns.describe("pr_merged_at", "2020")["known_at"] == "merge"
    assert columns.describe("author_prior_bug_rate", 0.2)["known_at"] == "later"
    assert columns.describe("total_churn", 3) == {"type": "number", "group": "size", "known_at": "review",
                                                  "uncertain": False, "note": "", "process": False}
    assert columns.describe("author_is_core_contributor", True)["uncertain"] is True
    assert columns.describe("title_word_count", 4)["process"] is True


def test_export_reader(tmp_path):
    folder = make_export(tmp_path / "data", n=20)
    with Export(str(folder)) as export:
        assert len(export.index()) == 20
        records = list(export.records(["apache/kafka#1003", "apache/kafka#1007"]))
        assert [r["pr"] for r in records] == [1003, 1007]
        assert export.blob("1" * 40) == BASE
        assert export.blob(None) is None and export.blob("f" * 40) is None
        assert export.patch("apache/kafka#1003").startswith("diff --git")
        assert export.columns["author_followers"]["known_at"] == "later"
    assert numeric(True) == 1.0 and numeric("x") is None and numeric(None) is None


def test_changed_files_skip_what_cannot_be_read(tmp_path):
    folder = make_export(tmp_path / "data", n=10)
    with Export(str(folder)) as export:
        records = {r["pr"]: r for r in export.records()}
        files, skipped = code.changed_files(export, records[1000])
        assert len(files) == 1 and files[0].head == HEAD and files[0].changed_head == {3, 4}
        files, skipped = code.changed_files(export, records[1005])
        assert files == [] and "not resolved" in skipped[0][1]
        files, skipped = code.changed_files(export, records[1000], languages=("python",))
        assert files == [] and skipped[0][1] == "language java"


def test_unchanged_lines_pair_one_to_one():
    mapping = code.unchanged_line_map(5, 6, {3}, {3, 4})
    assert mapping == {1: 1, 2: 2, 4: 5, 5: 6}
    assert code.unchanged_line_map(5, 9, {3}, {3}) == {}          # counts disagree: no pairing by lines


def have_java_parser():
    if not os.environ.get("PRRISK_MAIN"):
        return False
    try:
        import tree_sitter_java  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not have_java_parser(), reason="needs PRRISK_MAIN and tree-sitter (the model environment)")
def test_changed_methods_keep_a_method_whose_signature_changed():
    base = b"class A {\n  int f(int a) {\n    return a;\n  }\n  int g() {\n    return 2;\n  }\n}\n"
    head = b"class A {\n  int f(int a, int b) {\n    return a;\n  }\n  int g() {\n    return 3;\n  }\n}\n"
    changed = code.ChangedFile("A.java", None, "modified", "java", base, head, {2, 6}, {2, 6})
    found = {m.signature: m for m in code.MethodFinder().changed_methods(changed)}
    assert set(found) == {"A.f(int, int)", "A.g()"}
    assert found["A.f(int, int)"].kind == "modified" and found["A.f(int, int)"].base.signature == "A.f(int)"


def test_graph_writer_keeps_the_source_record_and_declares_the_extras(tmp_path):
    from mskit import graphs
    source = {"graph_version": "6.0-code-nodes", "build": {"schema_digest": "s", "extras": {"pr_columns": ["a"]}}}
    writer = graphs.GraphWriter(str(tmp_path), "pr-extras", {"pr_columns": ["b"]})
    row = writer.write("apache/kafka#12", dict(source))
    assert row["file"] == "graphs/apache_kafka/PR_12.pkl"
    build = graphs.load_graph(str(tmp_path / row["file"]))["build"]
    assert build["extras"] == {"pr_columns": ["a", "b"]} and build["schema_digest"] == "s"
    assert build["model_study"] == [{"step": "pr-extras"}]
    writer.record({"graph_builds": {".": {"code": "x"}}})
    assert (tmp_path / "graphs" / "apache_kafka" / "build_config.json").is_file()


def test_extras_never_repeat():
    from mskit.graphs import merge_extras
    assert merge_extras({"pr_columns": ["a"]}, {"method_embedding_dim": 768}) == {"pr_columns": ["a"],
                                                                                 "method_embedding_dim": 768}
    with pytest.raises(SystemExit):
        merge_extras({"pr_columns": ["a"]}, {"pr_columns": ["a"]})
