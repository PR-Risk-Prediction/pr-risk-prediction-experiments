"""The contract between explainers and models, and the helpers both sides use.

This module is imported inside every component environment, so it uses only the standard library and
Python 3.7 syntax (tests/test_compat.py checks both). docs/contract.md describes the protocol.

Model side. A model folder has an api.py whose load(run, instances, options) returns a handler with
the methods info, keys, instance, predict and, optionally, locate. The harness serves it with

    python -m cfstudy.protocol serve --api api.py --run <trained run> --instances <instances.jsonl>

which reads one JSON request per line on stdin and writes one JSON response per line on stdout.
Everything else the model writes to stdout, including the output of programs it starts, is sent to
stderr, so it cannot break the stream.

Explainer side. An explainer's script calls run_explainer(explain_one). It reads the run spec the
harness wrote, connects to the model (in its own process, or in the explainer's process for methods
that need the model itself, such as gradient-based ones), skips instances that are already done and
writes one record per instance.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
import types

PROTOCOL = 1
OPS = ("info", "keys", "instance", "predict", "locate", "parses")    # locate and parses are optional

# Variables that belong to the environment a process was started from. They are removed before a
# component starts, so one component's environment never leaks into another's.
FOREIGN_VARS = ("VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_SHLVL", "PYTHONHOME", "JAVA_HOME")


class ProtocolError(RuntimeError):
    """The model process stopped or broke the stream. The run cannot go on."""


class ModelError(RuntimeError):
    """The model answered a request with an error. Only that request failed."""


def log(message):
    sys.stderr.write("[cfstudy] %s\n" % message)
    sys.stderr.flush()


def child_env(add=None, unset=FOREIGN_VARS):
    """This process's environment without another environment's variables, plus the given ones."""
    env = dict(os.environ)
    for name in unset:
        env.pop(name, None)
    env.update(add or {})
    return env


# --------------------------------------------------------------------------- model side
def load_api(path):
    """Import a model's api.py from its path. Its folder goes first on sys.path for its own imports."""
    path = os.path.abspath(path)
    folder = os.path.dirname(path)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    name = "cfstudy_api_" + "".join(c if c.isalnum() else "_" for c in os.path.basename(folder))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capabilities(handler):
    return [op for op in OPS if callable(getattr(handler, op, None))]


def handle(handler, request):
    """The response to one request. Never raises: a failure becomes a response with ok set to false."""
    rid = request.get("id")
    op = request.get("op")
    try:
        if op not in OPS or not callable(getattr(handler, op, None)):
            raise ValueError("this model does not support the op %r" % (op,))
        result = getattr(handler, op)(**(request.get("args") or {}))
        return {"id": rid, "ok": True, "result": result}
    except Exception as exc:
        return {"id": rid, "ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
                "trace": traceback.format_exc(limit=6)}


def _send(stream, message):
    try:
        text = json.dumps(message)
    except (TypeError, ValueError) as exc:
        text = json.dumps({"id": message.get("id"), "ok": False,
                           "error": "the result is not JSON (%s). Return lists, numbers and strings, "
                                    "not arrays or tensors." % exc})
    stream.write(text + "\n")
    stream.flush()


def serve(handler, stdin, stdout, name=None):
    """Answer requests from stdin until it closes or a shutdown request arrives."""
    info = handler.info() if callable(getattr(handler, "info", None)) else {}
    _send(stdout, {"ready": True, "protocol": PROTOCOL, "name": name or info.get("name"),
                   "views": list(info.get("views", [])), "capabilities": capabilities(handler)})
    while True:
        line = stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError as exc:
            _send(stdout, {"id": None, "ok": False, "error": "the request is not JSON: %s" % exc})
            continue
        if request.get("op") == "shutdown":
            _send(stdout, {"id": request.get("id"), "ok": True, "result": None})
            break
        _send(stdout, handle(handler, request))
    close = getattr(handler, "close", None)
    if callable(close):
        close()


def _protocol_stream():
    """Keep the real stdout for the protocol and send everything else written to it to stderr.

    Done on the file descriptors, so output from C extensions and from programs the model starts (a
    Java tool, for example) goes to stderr too.
    """
    sys.stdout.flush()
    fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(fd, "w", buffering=1)


def serve_main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m cfstudy.protocol serve",
                                     description="Serve a model's api.py over stdin and stdout.")
    parser.add_argument("--api", required=True, help="the model's api.py")
    parser.add_argument("--run", default=None, help="the trained run folder")
    parser.add_argument("--instances", default=None, help="the dataset's instances.jsonl")
    parser.add_argument("--options", default="{}", help="model options as a JSON object")
    args = parser.parse_args(argv)
    stream = _protocol_stream()
    module = load_api(args.api)
    handler = module.load(run=args.run, instances=args.instances, options=json.loads(args.options))
    serve(handler, sys.stdin, stream)
    return 0


# --------------------------------------------------------------------------- explainer side
class _Model(object):
    """What an explainer sees of a model, however it is connected. Counts the calls it costs."""

    calls = 0     # predict requests
    scored = 0    # edited versions scored by those requests
    name = None
    views = ()
    capabilities = ()

    def request(self, op, **args):
        raise NotImplementedError

    def info(self):
        return self.request("info")

    def keys(self):
        return self.request("keys")

    def instance(self, key, view, **extra):
        return self.request("instance", key=key, view=view, **extra)

    def predict(self, key, view, edit_sets):
        """The model's score for each edit set. An empty edit set scores the instance unchanged."""
        self.calls += 1
        self.scored += len(edit_sets)
        scores = self.request("predict", key=key, view=view, edit_sets=edit_sets)
        if len(scores) != len(edit_sets):
            raise ModelError("asked for %d scores and got %d" % (len(edit_sets), len(scores)))
        return scores

    def locate(self, key, view, edits):
        return self.request("locate", key=key, view=view, edits=edits)

    def parses(self, key, view, edit_sets):
        """For each edit set, whether the edited code parses as well as before (None: nothing to parse)."""
        return self.request("parses", key=key, view=view, edit_sets=edit_sets)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class ModelClient(_Model):
    """A model served by its own process, usually in its own environment."""

    def __init__(self, command, cwd=None, env=None, unset=FOREIGN_VARS):
        self.calls = 0
        self.scored = 0
        self._next_id = 0
        self.proc = subprocess.Popen(command, cwd=cwd, env=child_env(env, unset), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, universal_newlines=True, bufsize=1)
        try:
            hello = self._receive()
            if not hello.get("ready") or hello.get("protocol") != PROTOCOL:
                raise ProtocolError("the model did not start as expected: %r" % (hello,))
        except ProtocolError:
            self._stop()
            raise
        self.name = hello.get("name")
        self.views = hello.get("views", [])
        self.capabilities = hello.get("capabilities", [])

    def _receive(self):
        line = self.proc.stdout.readline()
        if not line:
            raise ProtocolError("the model process stopped (exit code %s). Its log is above."
                                % self.proc.poll())
        try:
            return json.loads(line)
        except ValueError:
            raise ProtocolError("the model wrote a line that is not JSON: %r" % line[:300]) from None

    def request(self, op, **args):
        self._next_id += 1
        rid = self._next_id
        try:
            self.proc.stdin.write(json.dumps({"id": rid, "op": op, "args": args}) + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise ProtocolError("could not reach the model process: %s" % exc) from exc
        response = self._receive()
        if response.get("id") != rid:
            raise ProtocolError("request %r was answered with id %r" % (rid, response.get("id")))
        if not response.get("ok"):
            raise ModelError(response.get("error", "unknown error"))
        return response.get("result")

    def _stop(self, timeout=30):
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                stream.close()
            except OSError:
                pass

    def close(self, timeout=30):
        if self.proc.poll() is None:
            try:
                self.request("shutdown")
            except (ProtocolError, ModelError):
                pass
        self._stop(timeout)


class LocalModel(_Model):
    """A model loaded into the explainer's process, for methods that need the model itself.

    self.handler is the adapter's own object (for example one holding a PyTorch model). Results still
    pass through JSON, so a method sees the same values in both couplings.
    """

    def __init__(self, api, run=None, instances=None, options=None):
        self.calls = 0
        self.scored = 0
        self.handler = load_api(api).load(run=run, instances=instances, options=options or {})
        info = self.handler.info() if callable(getattr(self.handler, "info", None)) else {}
        self.name = info.get("name")
        self.views = list(info.get("views", []))
        self.capabilities = capabilities(self.handler)

    def request(self, op, **args):
        response = handle(self.handler, {"id": 0, "op": op, "args": args})
        if not response["ok"]:
            raise ModelError(response["error"])
        try:
            return json.loads(json.dumps(response["result"]))
        except (TypeError, ValueError) as exc:
            raise ModelError("the result of %s is not JSON (%s)" % (op, exc)) from exc

    def close(self):
        close = getattr(self.handler, "close", None)
        if callable(close):
            close()


def connect(model):
    """The model a run spec names: in this process for in-process coupling, otherwise a server."""
    if model.get("coupling") == "in-process":
        return LocalModel(model["api"], model.get("run"), model.get("instances"), model.get("options"))
    return ModelClient(model["command"], cwd=model.get("cwd"), env=model.get("env"))


def read_spec(argv=None):
    parser = argparse.ArgumentParser(description="Explain the instances of a run spec.")
    parser.add_argument("--spec", required=True, help="the spec.json the harness wrote")
    args, _ = parser.parse_known_args(argv)
    with open(args.spec, encoding="utf-8") as f:
        return json.load(f)


def read_records(path):
    """The records in a JSON lines file. A line cut short by a crash is skipped."""
    records = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except ValueError:
                        pass
    return records


class RecordWriter(object):
    """Appends one JSON record per line and flushes it, so a crash loses at most one instance."""

    def __init__(self, path):
        folder = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(folder):
            os.makedirs(folder)
        cut_short = False
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                cut_short = f.read(1) != b"\n"
        self.file = open(path, "a", encoding="utf-8", newline="\n")
        if cut_short:
            self.file.write("\n")

    def write(self, record):
        self.file.write(json.dumps(record, sort_keys=True) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


def run_explainer(explain_one, argv=None):
    """Explain every instance of the run spec with explain_one(model, key, ctx) and write the records.

    ctx holds view, threshold, params, info (the model's info) and original_score (the model's score
    for the unedited instance). By default only flagged instances are explained (original score at or
    above the threshold). params "only_flagged" = false explains every instance. An instance that the
    model does not list in its keys is skipped.

    explain_one returns a dict with at least found (bool), edits (a list) and final_score. The harness
    adds the key, the score before, the costs (calls, scored, seconds) and, when the model can, where
    the edits land in the code (locations).
    """
    spec = read_spec(argv)
    params = spec.get("params") or {}
    view = spec["view"]
    output = spec["output"]
    done = set(record.get("key") for record in read_records(output))
    keys = [key for key in spec["keys"] if key not in done]
    log("%s on %s: %d instances to explain, %d done already"
        % (spec["explainer"], spec["model"]["name"], len(keys), len(done)))
    writer = RecordWriter(output)
    try:
        with connect(spec["model"]) as model:
            info = model.info()
            threshold = float(params.get("threshold", info.get("threshold", 0.5)))
            only_flagged = bool(params.get("only_flagged", True))
            served = set(model.keys()) if keys and "keys" in model.capabilities else None
            for i, key in enumerate(keys, 1):
                record = {"key": key, "model": spec["model"]["name"], "explainer": spec["explainer"],
                          "view": view, "threshold": threshold}
                started = time.time()
                calls, scored = model.calls, model.scored
                if served is not None and key not in served:
                    record.update(found=False, skipped="not served by the model", calls=0, scored=0, seconds=0.0)
                    writer.write(record)
                    continue
                try:
                    original = float(model.predict(key, view, [[]])[0])
                    record["original_score"] = original
                    calls, scored = model.calls, model.scored    # the harness's own call is not a cost
                    if only_flagged and original < threshold:
                        record.update(found=False, skipped="not flagged")
                    else:
                        ctx = types.SimpleNamespace(view=view, threshold=threshold, params=params, info=info,
                                                    original_score=original)
                        record.update(explain_one(model, key, ctx))
                except ProtocolError:
                    raise
                except Exception as exc:
                    record.update(found=False, error="%s: %s" % (type(exc).__name__, exc))
                    log("%s failed: %s" % (key, traceback.format_exc(limit=6)))
                record.update(calls=model.calls - calls, scored=model.scored - scored,
                              seconds=round(time.time() - started, 3))
                if record.get("found") and "locate" in model.capabilities and "locations" not in record:
                    try:
                        record["locations"] = model.locate(key, view, record.get("edits") or [])
                    except ModelError as exc:
                        record["locate_error"] = str(exc)
                writer.write(record)
                if i % 25 == 0 or i == len(keys):
                    log("%d of %d explained" % (i, len(keys)))
    finally:
        writer.close()
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] != "serve":
        sys.stderr.write("usage: python -m cfstudy.protocol serve --api api.py "
                         "[--run DIR] [--instances FILE] [--options JSON]\n")
        return 2
    return serve_main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
