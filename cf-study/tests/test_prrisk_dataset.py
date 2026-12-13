"""The six-repository dataset's preparation (datasets/prrisk/prepare.py)."""

import importlib.util
import json

import pytest

from cfstudy.config import STUDY

spec = importlib.util.spec_from_file_location("prrisk_prepare", STUDY / "datasets" / "prrisk" / "prepare.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def write_split(root, folder, rows):
    path = root / folder
    path.mkdir(parents=True)
    for split in prepare.SPLITS:
        lines = ["pr_number,created_at,label"] + [f"{pr},2021-01-0{pr % 9 + 1}T00:00:00Z,{label}"
                                                 for pr, label, s in rows if s == split]
        (path / f"{split}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_each_repository_keys_its_own_prs(tmp_path):
    splits = tmp_path / "splits_prrisk"
    write_split(splits, "apache_kafka", [(5, 1, "train"), (6, 0, "val"), (7, 1, "test")])
    write_split(splits, "apache_camel", [(5, 0, "train"), (8, 1, "test")])          # PR 5 in both
    out = tmp_path / "instances.jsonl"
    assert prepare.main(["--splits", str(splits), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {r["key"] for r in rows} == {"apache/kafka#5", "apache/kafka#6", "apache/kafka#7",
                                        "apache/camel#5", "apache/camel#8"}
    camel5 = next(r for r in rows if r["key"] == "apache/camel#5")
    assert camel5 == {"key": "apache/camel#5", "repo": "apache/camel", "pr": 5, "label": 0, "split": "train",
                      "created_at": "2021-01-06T00:00:00Z"}


def test_a_pr_in_two_splits_of_one_repository_is_refused(tmp_path):
    splits = tmp_path / "splits_prrisk"
    write_split(splits, "apache_kafka", [(5, 1, "train"), (5, 1, "test")])
    with pytest.raises(SystemExit):
        prepare.main(["--splits", str(splits), "--out", str(tmp_path / "out.jsonl")])


def test_folder_names_give_owner_and_repository():
    assert prepare.repo_of("apache_kafka") == "apache/kafka"
    assert prepare.repo_of("hibernate_hibernate-orm") == "hibernate/hibernate-orm"
    with pytest.raises(ValueError):
        prepare.repo_of("kafka")
