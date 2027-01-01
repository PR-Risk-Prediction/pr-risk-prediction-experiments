"""The draw of commits for the slow methods (models/kg-commit/sample.py)."""
import importlib.util
import json

from cfstudy.config import STUDY

spec = importlib.util.spec_from_file_location("kg_sample", STUDY / "models" / "kg-commit" / "sample.py")
sample = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sample)


def test_only_flagged_commits_are_drawn_and_a_larger_draw_keeps_the_smaller(tmp_path):
    rows = [{"key": f"apache/kafka@{i}", "original_score": i / 100, "threshold": 0.5} for i in range(100)]
    rows.append({"key": "apache/kafka@failed", "error": "no score"})
    (tmp_path / "kafka").mkdir()
    (tmp_path / "kafka" / "explanations.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    keys = sample.flagged(tmp_path)["kafka"]
    assert len(keys) == 50 and "apache/kafka@50" in keys and "apache/kafka@49" not in keys
    ten, twenty = sample.draw(keys, 10, 42), sample.draw(keys, 20, 42)
    assert twenty[:10] == ten and len(set(twenty)) == 20
    assert sorted(sample.draw(keys, 500, 42)) == keys
