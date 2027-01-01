import io
import json

import pytest

from cfstudy.protocol import (
    LocalModel,
    ModelClient,
    ModelError,
    ProtocolError,
    RecordWriter,
    handle,
    read_records,
    run_explainer,
    serve,
)
from conftest import TEMPLATE_MODEL, TOY_INSTANCES, protocol_env, serve_command


class Echo:
    def info(self):
        return {"name": "echo", "views": ["v"]}

    def keys(self):
        return ["a"]

    def predict(self, key, view, edit_sets):
        if view != "v":
            raise ValueError("no such view")
        return [float(len(edits)) for edits in edit_sets]


def test_handle_answers_errors_instead_of_raising():
    assert handle(Echo(), {"id": 1, "op": "keys"}) == {"id": 1, "ok": True, "result": ["a"]}
    unsupported = handle(Echo(), {"id": 2, "op": "locate", "args": {}})
    assert not unsupported["ok"] and "does not support" in unsupported["error"]
    failed = handle(Echo(), {"id": 3, "op": "predict", "args": {"key": "a", "view": "x", "edit_sets": [[]]}})
    assert not failed["ok"] and "no such view" in failed["error"]


def test_serve_says_ready_answers_and_stops_at_shutdown():
    requests = [{"id": 1, "op": "predict", "args": {"key": "a", "view": "v", "edit_sets": [[], [1, 2]]}},
                {"id": 2, "op": "shutdown"}, {"id": 3, "op": "keys"}]
    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests) + "not json\n")
    stdout = io.StringIO()
    serve(Echo(), stdin, stdout)
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert lines[0]["ready"] and lines[0]["capabilities"] == ["info", "keys", "predict"]
    assert lines[1] == {"id": 1, "ok": True, "result": [0.0, 2.0]}
    assert lines[2]["id"] == 2 and len(lines) == 3          # nothing is read after shutdown


def test_client_talks_to_a_model_in_another_process(toy_run):
    with ModelClient(serve_command(TEMPLATE_MODEL / "api.py", toy_run), env=protocol_env()) as model:
        assert model.name == "_template" and model.views == ["features"]
        assert "locate" not in model.capabilities
        assert len(model.keys()) == 30
        features = model.instance("t01", "features")
        original, edited = model.predict("t01", "features", [[], [{"op": "set", "feature": "la", "value": 0}]])
        assert 0 <= edited < original <= 1 and features["la"] == 140
        assert (model.calls, model.scored) == (1, 2)
        with pytest.raises(ModelError, match="only the 'features' view"):
            model.predict("t01", "graph", [[]])
        assert model.keys()                                   # an error does not break the stream
        proc = model.proc
    assert proc.poll() == 0


def test_local_model_gives_the_same_answers(toy_run):
    edits = [[], [{"op": "set", "feature": "nf", "value": 1}]]
    local = LocalModel(str(TEMPLATE_MODEL / "api.py"), str(toy_run), str(TOY_INSTANCES), {})
    with ModelClient(serve_command(TEMPLATE_MODEL / "api.py", toy_run), env=protocol_env()) as remote:
        assert local.predict("t05", "features", edits) == remote.predict("t05", "features", edits)


def test_output_from_the_model_cannot_break_the_stream(tmp_path):
    api = tmp_path / "noisy" / "api.py"
    api.parent.mkdir()
    api.write_text(
        "import os, sys\n"
        "print('loading')\n"
        "class M:\n"
        "    def info(self):\n"
        "        return {'name': 'noisy', 'views': ['v']}\n"
        "    def predict(self, key, view, edit_sets):\n"
        "        print('python output')\n"
        "        os.write(1, b'file descriptor output\\n')\n"
        "        return [0.5 for _ in edit_sets]\n"
        "def load(run, instances, options):\n"
        "    print('in load')\n"
        "    return M()\n")
    command = [c for c in serve_command(api, tmp_path) if c not in ("--instances", str(TOY_INSTANCES))]
    with ModelClient(command, env=protocol_env()) as model:
        assert model.predict("k", "v", [[], []]) == [0.5, 0.5]


def test_a_model_that_dies_is_a_protocol_error(tmp_path):
    api = tmp_path / "broken" / "api.py"
    api.parent.mkdir()
    api.write_text("def load(run, instances, options):\n    raise SystemExit(3)\n")
    with pytest.raises(ProtocolError, match="stopped"):
        ModelClient(serve_command(api, tmp_path), env=protocol_env())


def test_an_instance_that_the_model_does_not_serve_is_skipped(toy_run, tmp_path):
    spec = {"explainer": "none", "view": "features", "keys": ["t01", "not there"], "params": {"only_flagged": False},
            "output": str(tmp_path / "records.jsonl"),
            "model": {"name": "toy", "coupling": "in-process", "api": str(TEMPLATE_MODEL / "api.py"),
                      "run": str(toy_run), "instances": str(TOY_INSTANCES)}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    asked = []
    run_explainer(lambda model, key, ctx: asked.append(key) or {"found": False, "edits": [], "final_score": 0.0},
                  ["--spec", str(tmp_path / "spec.json")])
    first, second = read_records(spec["output"])
    assert asked == ["t01"] and "skipped" not in first
    assert second["key"] == "not there" and second["skipped"] == "not served by the model" and not second["found"]


def test_records_survive_a_line_cut_short(tmp_path):
    path = tmp_path / "out" / "explanations.jsonl"
    writer = RecordWriter(str(path))
    writer.write({"key": "a"})
    writer.close()
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"key": "b", "fou')                         # a crash in the middle of a line
    writer = RecordWriter(str(path))
    writer.write({"key": "c"})
    writer.close()
    assert [r["key"] for r in read_records(str(path))] == ["a", "c"]


def test_the_optional_parse_check_passes_through_when_a_model_offers_it():
    from cfstudy.protocol import capabilities, handle

    class Parsing:
        def parses(self, key, view, edit_sets):
            return [len(edits) < 2 for edits in edit_sets]

    class Plain:
        pass

    assert "parses" in capabilities(Parsing()) and "parses" not in capabilities(Plain())
    answer = handle(Parsing(), {"id": 1, "op": "parses", "args": {"key": "k", "view": "code",
                                                                  "edit_sets": [[], [{}, {}]]}})
    assert answer == {"id": 1, "ok": True, "result": [True, False]}
    assert handle(Plain(), {"id": 2, "op": "parses", "args": {}})["ok"] is False
