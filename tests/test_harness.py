"""Independent, test-first QA for the Fantastic Intern mini agent harness.

Written against the stated contract only (app.py at repo root, stdlib only,
importable as ``app``). No real model is ever loaded: Ollama is replaced by a
fake localhost HTTP server that records every request, so tests can prove
e.g. that /api/pull is never called.

Run:  python -m unittest discover -s tests -v
  or: python -m unittest tests.test_harness -v   (from repo root)
"""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Make `app` importable regardless of the cwd unittest is launched from.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app  # noqa: E402


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def write(root, rel, content):
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def paths_of(entries):
    """Normalise a list of paths-or-dicts to a list of path strings."""
    out = []
    for e in entries or []:
        if isinstance(e, dict):
            out.append(str(e.get("path", e)))
        else:
            out.append(str(e))
    return out


class WorkspaceCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()


# --------------------------------------------------------------------------
# Fake Ollama
# --------------------------------------------------------------------------

class _FakeOllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.server.requests.append(("GET", self.path, None))
        if self.path == "/api/tags":
            self._send_json(200, {"models": [{"name": m} for m in self.server.models]})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode() or "{}")
        except Exception:
            body = {"_raw": raw.decode(errors="replace")}
        self.server.requests.append(("POST", self.path, body))
        if self.path == "/api/generate":
            self.server.generate_started.set()
            if self.server.delay:
                time.sleep(self.server.delay)
            self._send_json(200, {"response": self.server.generate_response,
                                  "done": True})
        elif self.path == "/api/pull":
            # Recorded above; tests assert this is never reached.
            self._send_json(200, {"status": "success"})
        else:
            self._send_json(404, {"error": "not found"})


class FakeOllama:
    def __init__(self, models=("fake-model",), generate_response="hello", delay=0):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
        self.server.requests = []
        self.server.models = list(models)
        self.server.generate_response = generate_response
        self.server.delay = delay
        self.server.generate_started = threading.Event()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]

    @property
    def requests(self):
        return self.server.requests

    def paths(self):
        return [(m, p) for m, p, _ in self.server.requests]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def closed_port_url():
    """A localhost URL where nothing is listening."""
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return "http://127.0.0.1:%d" % port


# --------------------------------------------------------------------------
# is_secret_path / safe_join
# --------------------------------------------------------------------------

class TestIsSecretPath(unittest.TestCase):
    def test_secret_paths(self):
        for rel in [".env", ".env.local", ".env.production", "x.pem", "x.key",
                    "id_rsa", "id_ed25519", "credentials.json",
                    "config/secret.txt", ".ssh/id_ed25519", "a/b/.env",
                    "./.env", "certs/server.key", ".aws/credentials"]:
            with self.subTest(rel=rel):
                self.assertTrue(app.is_secret_path(rel), rel)

    def test_non_secret_paths(self):
        for rel in ["main.py", "README.md", "src/app.py", "environment.py",
                    "keyboard.py", "secretary.py", "docs/guide.md",
                    "config/settings.toml", "tests/test_main.py"]:
            with self.subTest(rel=rel):
                self.assertFalse(app.is_secret_path(rel), rel)


class TestSafeJoin(WorkspaceCase):
    def test_normal_paths_inside_root(self):
        for rel in ["main.py", "src/pkg/mod.py", "a/./b.txt"]:
            with self.subTest(rel=rel):
                joined = app.safe_join(self.root, rel)
                self.assertIsInstance(joined, str)
                self.assertTrue(os.path.isabs(joined))
                self.assertTrue(
                    os.path.commonpath([joined, os.path.abspath(self.root)])
                    == os.path.abspath(self.root))

    def test_traversal_and_absolute_rejected(self):
        for rel in ["../escape", "/etc/passwd", "a/../../b", "", "..",
                    "../../etc/passwd", "a/b/../../../c"]:
            with self.subTest(rel=rel):
                with self.assertRaises(ValueError):
                    app.safe_join(self.root, rel)

    def test_secret_paths_rejected(self):
        for rel in [".env", "config/.env", "x.key", "x.pem", ".ssh/id_rsa",
                    "credentials.json"]:
            with self.subTest(rel=rel):
                with self.assertRaises(ValueError):
                    app.safe_join(self.root, rel)

    def test_symlink_escape_rejected(self):
        # Stricter than the literal contract, but a harness that can be
        # escaped via a symlink is not safe. Flagged in the QA report.
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        write(outside.name, "outside.txt", "outside")
        try:
            os.symlink(outside.name, os.path.join(self.root, "link"))
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(ValueError):
            app.safe_join(self.root, "link/outside.txt")


# --------------------------------------------------------------------------
# scan_workspace
# --------------------------------------------------------------------------

class TestScanWorkspace(WorkspaceCase):
    def setUp(self):
        super().setUp()
        write(self.root, "hello.py", "def greet():\n    return 1\n")
        write(self.root, "src/util.py", "X = 1\n")
        write(self.root, "README.md", "# Hi\n")
        write(self.root, "web/app.js", "console.log(1);\n")
        write(self.root, "tests/test_hello.py",
              "import unittest\nclass T(unittest.TestCase):\n"
              "    def test_ok(self): self.assertTrue(True)\n")
        write(self.root, "pyproject.toml", "[project]\nname='x'\n")
        write(self.root, "requirements.txt", "requests\n")
        # Must be excluded:
        write(self.root, ".env", "SECRET_TOKEN_XYZ=abc\n")
        write(self.root, "server.key", "PRIVATE KEY MATERIAL\n")
        write(self.root, "cert.pem", "CERT\n")
        write(self.root, ".git/config", "[core]\n")
        write(self.root, "node_modules/pkg/index.js", "module.exports=1;\n")
        write(self.root, ".fantastic-intern/checkpoints/abc/hello.py", "old\n")
        self.scan = app.scan_workspace(self.root)

    def test_shape(self):
        for key in ["files", "languages", "total_files", "total_bytes",
                    "tree", "manifests", "tests"]:
            self.assertIn(key, self.scan)
        self.assertIsInstance(self.scan["files"], list)
        self.assertIsInstance(self.scan["languages"], dict)
        self.assertIsInstance(self.scan["tree"], list)
        self.assertTrue(all(isinstance(t, str) for t in self.scan["tree"]))

    def test_file_entries(self):
        for f in self.scan["files"]:
            self.assertIn("path", f)
            self.assertIn("size", f)
            self.assertIn("language", f)
            self.assertFalse(str(f["path"]).startswith("/"),
                             "paths should be workspace-relative")
        by_path = {f["path"]: f for f in self.scan["files"]}
        self.assertIn("hello.py", by_path)
        self.assertEqual(by_path["hello.py"]["size"],
                         len("def greet():\n    return 1\n"))
        self.assertTrue(by_path["hello.py"]["language"])

    def test_exclusions(self):
        paths = paths_of(self.scan["files"])
        joined = "\n".join(paths + self.scan["tree"])
        for banned in [".env", "server.key", "cert.pem", ".git",
                       "node_modules", ".fantastic-intern"]:
            self.assertNotIn(banned, joined, banned)

    def test_totals_match_files(self):
        self.assertEqual(self.scan["total_files"], len(self.scan["files"]))
        self.assertEqual(self.scan["total_bytes"],
                         sum(f["size"] for f in self.scan["files"]))

    def test_languages_counted(self):
        langs = {str(k).lower(): v for k, v in self.scan["languages"].items()}
        self.assertTrue(langs)
        self.assertTrue(all(isinstance(v, int) and v > 0 for v in langs.values()))
        py_count = sum(v for k, v in langs.items() if "py" in k)
        self.assertGreaterEqual(py_count, 3)  # hello, util, test_hello

    def test_manifests_and_tests_detected(self):
        manifests = "\n".join(paths_of(self.scan["manifests"]))
        self.assertTrue("pyproject.toml" in manifests
                        or "requirements.txt" in manifests, manifests)
        tests = "\n".join(paths_of(self.scan["tests"]))
        self.assertIn("test_hello.py", tests)

    def test_tree_mentions_files(self):
        self.assertIn("hello.py", "\n".join(self.scan["tree"]))

    def test_empty_workspace(self):
        with tempfile.TemporaryDirectory() as empty:
            scan = app.scan_workspace(empty)
            self.assertEqual(scan["total_files"], 0)
            self.assertEqual(scan["files"], [])


# --------------------------------------------------------------------------
# build_context
# --------------------------------------------------------------------------

class TestBuildContext(WorkspaceCase):
    def setUp(self):
        super().setUp()
        write(self.root, "greeting.py",
              "# greeting module\ndef greeting():\n    return 'GREETING_MARKER'\n")
        write(self.root, "cooking.py", "def boil():\n    return 'water'\n")
        write(self.root, ".env", "SECRET_TOKEN_XYZ=supersecretvalue\n")
        write(self.root, "server.key", "KEY_MATERIAL_XYZ\n")

    def test_shape_and_relevance(self):
        ctx = app.build_context(self.root, "fix the greeting function")
        for key in ["keywords", "files", "text", "chars"]:
            self.assertIn(key, ctx)
        self.assertIn("greeting", [str(k).lower() for k in ctx["keywords"]])
        self.assertTrue(ctx["files"])
        for f in ctx["files"]:
            self.assertIn("path", f)
            self.assertIn("score", f)
        self.assertEqual(paths_of(ctx["files"])[0], "greeting.py")
        self.assertIn("GREETING_MARKER", ctx["text"])

    def test_secret_content_never_included(self):
        ctx = app.build_context(self.root, "what is the secret token xyz")
        self.assertNotIn("supersecretvalue", ctx["text"])
        self.assertNotIn("SECRET_TOKEN_XYZ", ctx["text"])
        self.assertNotIn("KEY_MATERIAL_XYZ", ctx["text"])
        self.assertNotIn(".env", paths_of(ctx["files"]))
        self.assertNotIn("server.key", paths_of(ctx["files"]))

    def test_budget_respected(self):
        write(self.root, "big_greeting.py",
              "# greeting\n" + ("greeting filler line\n" * 2000))
        ctx = app.build_context(self.root, "greeting", budget_chars=500)
        self.assertLessEqual(ctx["chars"], 500)
        self.assertLessEqual(len(ctx["text"]), 500)

    def test_default_budget(self):
        ctx = app.build_context(self.root, "greeting")
        self.assertLessEqual(ctx["chars"], 12000)


# --------------------------------------------------------------------------
# parse_proposal
# --------------------------------------------------------------------------

class TestParseProposal(unittest.TestCase):
    def test_raw_json_find_replace(self):
        out = app.parse_proposal(json.dumps({
            "plan": ["change return value"],
            "edits": [{"path": "hello.py", "find": "return 1",
                       "replace": "return 2"}]}))
        self.assertEqual(out["plan"], ["change return value"])
        self.assertEqual(len(out["edits"]), 1)
        self.assertEqual(out["edits"][0]["path"], "hello.py")

    def test_fenced_json(self):
        text = "```json\n" + json.dumps({
            "plan": ["p"],
            "edits": [{"path": "new.py", "content": "x = 1\n"}]}) + "\n```"
        out = app.parse_proposal(text)
        self.assertEqual(out["edits"][0]["content"], "x = 1\n")

    def test_content_form_and_five_edits_ok(self):
        edits = [{"path": "f%d.py" % i, "content": "x=%d\n" % i}
                 for i in range(5)]
        out = app.parse_proposal(json.dumps({"plan": [], "edits": edits}))
        self.assertEqual(len(out["edits"]), 5)

    def test_garbage_raises(self):
        for text in ["hello, no json here", "{not json", "", "[]",
                     json.dumps({"plan": [], "edits": "nope"}),
                     json.dumps({"edits": [{"find": "a", "replace": "b"}]})]:
            with self.subTest(text=text[:40]):
                with self.assertRaises(ValueError):
                    app.parse_proposal(text)

    def test_too_many_edits_raises(self):
        edits = [{"path": "f%d.py" % i, "content": "x\n"} for i in range(6)]
        with self.assertRaises(ValueError):
            app.parse_proposal(json.dumps({"plan": [], "edits": edits}))

    def test_traversal_and_secret_paths_raise(self):
        for path in ["../evil.py", "/etc/passwd", "a/../../b.py", ".env",
                     "config/secret.txt", "x.pem", ".ssh/id_rsa"]:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    app.parse_proposal(json.dumps(
                        {"plan": [], "edits": [{"path": path, "content": "x"}]}))

    def test_edit_without_find_or_content_raises(self):
        with self.assertRaises(ValueError):
            app.parse_proposal(json.dumps(
                {"plan": [], "edits": [{"path": "a.py", "replace": "b"}]}))
        with self.assertRaises(ValueError):
            app.parse_proposal(json.dumps(
                {"plan": [], "edits": [{"path": "a.py"}]}))


# --------------------------------------------------------------------------
# make_diff / apply_edits / rollback
# --------------------------------------------------------------------------

class TestDiffApplyRollback(WorkspaceCase):
    def setUp(self):
        super().setUp()
        write(self.root, "hello.py", "def greet():\n    return 1\n")
        write(self.root, "dup.py", "x = 1\nx = 1\n")

    def test_make_diff_modify(self):
        diff = app.make_diff(self.root, [
            {"path": "hello.py", "find": "return 1", "replace": "return 2"}])
        self.assertIsInstance(diff, str)
        self.assertIn("---", diff)
        self.assertIn("+++", diff)
        self.assertIn("@@", diff)
        self.assertIn("-    return 1", diff)
        self.assertIn("+    return 2", diff)
        self.assertIn("hello.py", diff)
        # Diffing must not modify the file.
        self.assertIn("return 1", Path(self.root, "hello.py").read_text())

    def test_make_diff_new_file(self):
        diff = app.make_diff(self.root, [
            {"path": "brand_new.py", "content": "y = 2\n"}])
        self.assertIn("+++", diff)
        self.assertIn("+y = 2", diff)

    def test_make_diff_find_must_occur_exactly_once(self):
        with self.assertRaises(ValueError):  # zero occurrences
            app.make_diff(self.root, [
                {"path": "hello.py", "find": "return 99", "replace": "x"}])
        with self.assertRaises(ValueError):  # two occurrences
            app.make_diff(self.root, [
                {"path": "dup.py", "find": "x = 1", "replace": "x = 2"}])

    def test_make_diff_traversal_and_secret_raise(self):
        for path in ["../evil.py", "/etc/passwd", ".env", "x.key"]:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    app.make_diff(self.root,
                                  [{"path": path, "content": "x\n"}])

    def test_apply_and_rollback(self):
        result = app.apply_edits(self.root, [
            {"path": "hello.py", "find": "return 1", "replace": "return 2"},
            {"path": "created.py", "content": "z = 3\n"}])
        checkpoint_id = result["checkpoint_id"]
        self.assertIsInstance(checkpoint_id, str)
        self.assertTrue(checkpoint_id)
        self.assertNotIn("/", checkpoint_id)
        changed = paths_of(result["changed"])
        self.assertIn("hello.py", changed)
        self.assertIn("created.py", changed)
        self.assertIn("return 2", Path(self.root, "hello.py").read_text())
        self.assertEqual(Path(self.root, "created.py").read_text(), "z = 3\n")

        # Backup exists under .fantastic-intern/checkpoints/<id>/ and holds
        # the original content somewhere inside it.
        backup_dir = (Path(self.root) / ".fantastic-intern" / "checkpoints"
                      / checkpoint_id)
        self.assertTrue(backup_dir.is_dir(), str(backup_dir))
        backup_text = "".join(
            p.read_text(errors="replace")
            for p in backup_dir.rglob("*") if p.is_file())
        self.assertIn("return 1", backup_text)

        app.rollback(self.root, checkpoint_id)
        self.assertIn("return 1", Path(self.root, "hello.py").read_text())
        self.assertFalse(Path(self.root, "created.py").exists())

    def test_apply_creates_nested_new_file(self):
        # Ambiguity: contract says create-new-file; nested parents assumed.
        result = app.apply_edits(self.root, [
            {"path": "pkg/sub/mod.py", "content": "a = 1\n"}])
        self.assertEqual(
            Path(self.root, "pkg/sub/mod.py").read_text(), "a = 1\n")
        app.rollback(self.root, result["checkpoint_id"])
        self.assertFalse(Path(self.root, "pkg/sub/mod.py").exists())

    def test_apply_is_atomic_on_invalid_edit(self):
        with self.assertRaises(ValueError):
            app.apply_edits(self.root, [
                {"path": "hello.py", "find": "return 1",
                 "replace": "return 2"},
                {"path": "newfile.py", "content": "n = 1\n"},
                {"path": "dup.py", "find": "not present", "replace": "x"}])
        # Nothing changed: no partial apply, no created file.
        self.assertIn("return 1", Path(self.root, "hello.py").read_text())
        self.assertFalse(Path(self.root, "newfile.py").exists())

    def test_apply_rejects_traversal_and_secret(self):
        for path in ["../evil.py", ".env", "x.pem"]:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    app.apply_edits(self.root,
                                    [{"path": path, "content": "x\n"}])
        self.assertFalse(Path(self.root).parent.joinpath("evil.py").exists()
                         and Path(self.root, ".env").exists())

    def test_rollback_bogus_and_traversal_ids_raise(self):
        for cid in ["does-not-exist-123", "../../etc", "../x", "", "a/b"]:
            with self.subTest(cid=cid):
                with self.assertRaises(ValueError):
                    app.rollback(self.root, cid)


# --------------------------------------------------------------------------
# OllamaClient (fake server only; never a real model, never /api/pull)
# --------------------------------------------------------------------------

class TestOllamaClient(unittest.TestCase):
    def test_status_model_present(self):
        fake = FakeOllama(models=["fake-model", "other:1b"])
        self.addCleanup(fake.close)
        client = app.OllamaClient(fake.url, "fake-model", timeout=5)
        status = client.status()
        self.assertTrue(status["reachable"])
        self.assertTrue(status["model_present"])
        self.assertIn("fake-model", [str(m) for m in status["models"]])
        self.assertIn("error", status)
        self.assertIn(("GET", "/api/tags"), fake.paths())
        self.assertNotIn(("POST", "/api/pull"), fake.paths())

    def test_status_model_absent(self):
        fake = FakeOllama(models=["someone-else:3b"])
        self.addCleanup(fake.close)
        client = app.OllamaClient(fake.url, "fake-model", timeout=5)
        status = client.status()
        self.assertTrue(status["reachable"])
        self.assertFalse(status["model_present"])
        self.assertNotIn(("POST", "/api/pull"), fake.paths())

    def test_status_unreachable_no_raise(self):
        client = app.OllamaClient(closed_port_url(), "fake-model", timeout=2)
        status = client.status()  # must not raise
        self.assertFalse(status["reachable"])
        self.assertFalse(status["model_present"])
        self.assertEqual(status["models"], [])
        self.assertTrue(status["error"])

    def test_generate_posts_non_streaming(self):
        fake = FakeOllama(generate_response="the answer")
        self.addCleanup(fake.close)
        client = app.OllamaClient(fake.url, "fake-model", timeout=5)
        out = client.generate("say something")
        self.assertEqual(out, "the answer")
        posts = [(p, b) for m, p, b in fake.requests if m == "POST"]
        self.assertEqual(len(posts), 1)
        path, body = posts[0]
        self.assertEqual(path, "/api/generate")
        self.assertEqual(body.get("model"), "fake-model")
        self.assertEqual(body.get("prompt"), "say something")
        self.assertIs(body.get("stream"), False)
        self.assertNotIn(("POST", "/api/pull"), fake.paths())


# --------------------------------------------------------------------------
# run_test allowlist
# --------------------------------------------------------------------------

class TestRunTest(WorkspaceCase):
    def test_allowlist_shape(self):
        self.assertIsInstance(app.ALLOWED_TEST_COMMANDS, dict)
        self.assertIn("python-unittest", app.ALLOWED_TEST_COMMANDS)
        for cid, argv in app.ALLOWED_TEST_COMMANDS.items():
            self.assertIsInstance(argv, list, cid)
            self.assertTrue(all(isinstance(a, str) for a in argv), cid)
            self.assertNotIn(";", " ".join(argv))
            self.assertNotIn("&&", " ".join(argv))
        self.assertIn("python",
                      app.ALLOWED_TEST_COMMANDS["python-unittest"][0].lower())

    def test_unknown_and_shell_strings_raise(self):
        for cid in ["rm -rf /", "python -m unittest", "no-such-command",
                    "", "python-unittest; rm -rf /"]:
            with self.subTest(cid=cid):
                with self.assertRaises(ValueError):
                    app.run_test(self.root, cid)

    def test_passing_unittest(self):
        # Contract-literal: a temp workspace with a passing test (at the
        # workspace root, no tests/ directory) => returncode 0.
        write(self.root, "test_sample.py",
              "import unittest\n"
              "class T(unittest.TestCase):\n"
              "    def test_ok(self): self.assertEqual(1 + 1, 2)\n")
        result = app.run_test(self.root, "python-unittest", timeout=30)
        self.assertEqual(result["command_id"], "python-unittest")
        self.assertEqual(result["returncode"], 0, result.get("output"))
        self.assertFalse(result["timed_out"])
        self.assertIsInstance(result["output"], str)

    def test_failing_unittest_nonzero(self):
        # tests/ layout as well as root, so this exercises a genuinely
        # failing test under either discovery style (not a discovery error).
        body = ("import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_bad(self): self.assertEqual(1, 2)\n")
        write(self.root, "test_sample.py", body)
        write(self.root, "tests/__init__.py", "")
        write(self.root, "tests/test_sample.py", body)
        result = app.run_test(self.root, "python-unittest", timeout=30)
        self.assertNotEqual(result["returncode"], 0)
        self.assertFalse(result["timed_out"])
        self.assertIn("FAIL", result["output"])

    def test_timeout(self):
        body = ("import time, unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_slow(self): time.sleep(10)\n")
        write(self.root, "test_slow.py", body)
        write(self.root, "tests/__init__.py", "")
        write(self.root, "tests/test_slow.py", body)
        result = app.run_test(self.root, "python-unittest", timeout=1)
        self.assertTrue(result["timed_out"])


# --------------------------------------------------------------------------
# TASK_STATE.md
# --------------------------------------------------------------------------

class TestTaskState(WorkspaceCase):
    def test_read_absent_is_empty_string(self):
        self.assertEqual(app.read_task_state(self.root), "")

    def test_write_then_read(self):
        # plan/done passed as lists (contract does not state their type;
        # flagged as an ambiguity in the QA report).
        app.write_task_state(self.root, "Ship the greeting fix",
                             ["edit hello.py", "run tests"],
                             ["scanned workspace"],
                             "python-unittest: pass",
                             "Ask user to review the diff")
        state_file = Path(self.root, "TASK_STATE.md")
        self.assertTrue(state_file.is_file())
        text = app.read_task_state(self.root)
        self.assertIn("Ship the greeting fix", text)
        self.assertIn("Ask user to review the diff", text)
        self.assertIn("Ship the greeting fix", state_file.read_text())


# --------------------------------------------------------------------------
# HTTP server
# --------------------------------------------------------------------------

PROPOSAL = {
    "plan": ["change greet to return 2"],
    "edits": [{"path": "hello.py", "find": "return 1", "replace": "return 2"}],
}


class TestHttpServer(WorkspaceCase):
    def setUp(self):
        super().setUp()
        write(self.root, "hello.py", "def greet():\n    return 1\n")
        write(self.root, "test_hello.py",
              "import unittest\n"
              "class T(unittest.TestCase):\n"
              "    def test_ok(self): self.assertTrue(True)\n")
        # Also under tests/, so /api/test wiring is verified under either
        # unittest discovery style. (Root-only discovery is covered, and
        # currently failing, in TestRunTest.test_passing_unittest.)
        write(self.root, "tests/__init__.py", "")
        write(self.root, "tests/test_hello.py",
              "import unittest\n"
              "class T(unittest.TestCase):\n"
              "    def test_ok(self): self.assertTrue(True)\n")
        write(self.root, ".env", "SECRET_TOKEN_XYZ=supersecretvalue\n")
        self.fake = FakeOllama(models=["fake-model"],
                               generate_response=json.dumps(PROPOSAL))
        self.addCleanup(self.fake.close)
        self.server = app.make_server("127.0.0.1", 0, self.root,
                                      self.fake.url, "fake-model")
        self.assertIsInstance(self.server, ThreadingHTTPServer)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()

    # -- tiny client -------------------------------------------------------
    def request(self, method, path, body=None, raw=None):
        data = raw
        headers = {}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data,
                                     headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, resp.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(errors="replace")

    def get_json(self, path):
        status, text = self.request("GET", path)
        return status, json.loads(text)

    def post_json(self, path, body):
        status, text = self.request("POST", path, body=body)
        try:
            return status, json.loads(text)
        except Exception:
            return status, {"_raw": text}

    # -- tests -------------------------------------------------------------
    def test_health(self):
        status, data = self.get_json("/health")
        self.assertEqual(status, 200)
        self.assertIs(data["ok"], True)

    def test_index_html(self):
        status, text = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Fantastic Intern", text)

    def test_api_status(self):
        status, data = self.get_json("/api/status")
        self.assertEqual(status, 200)
        self.assertIsInstance(data, dict)
        self.assertTrue(data)

    def test_api_scan_excludes_secrets(self):
        status, data = self.get_json("/api/scan")
        self.assertEqual(status, 200)
        self.assertIn("hello.py", paths_of(data["files"]))
        self.assertNotIn(".env", paths_of(data["files"]))
        self.assertNotIn("supersecretvalue", json.dumps(data))

    def test_propose_apply_rollback_flow(self):
        status, data = self.post_json("/api/propose",
                                      {"task": "make greet return 2"})
        self.assertEqual(status, 200, data)
        self.assertTrue(data["proposal_id"])
        self.assertTrue(data["plan"])
        self.assertIn("+    return 2", data["diff"])
        # Proposing must not change the file yet.
        self.assertIn("return 1", Path(self.root, "hello.py").read_text())
        self.assertNotIn(("POST", "/api/pull"), self.fake.paths())

        status, applied = self.post_json(
            "/api/apply", {"proposal_id": data["proposal_id"]})
        self.assertEqual(status, 200, applied)
        self.assertTrue(applied["checkpoint_id"])
        self.assertIn("return 2", Path(self.root, "hello.py").read_text())

        status, rolled = self.post_json(
            "/api/rollback", {"checkpoint_id": applied["checkpoint_id"]})
        self.assertEqual(status, 200, rolled)
        self.assertIn("return 1", Path(self.root, "hello.py").read_text())

    def test_api_test_allowlisted(self):
        status, data = self.post_json("/api/test",
                                      {"command_id": "python-unittest"})
        self.assertEqual(status, 200, data)
        self.assertEqual(data["returncode"], 0, data)

    def test_api_test_shell_string_rejected_400(self):
        status, _ = self.post_json("/api/test",
                                   {"command_id": "rm -rf /"})
        self.assertEqual(status, 400)

    def test_garbage_json_400(self):
        status, _ = self.request("POST", "/api/propose", raw=b"not json{{{")
        self.assertEqual(status, 400)

    def test_oversized_body_400(self):
        # Contract: oversized => 400. Exact limit is unspecified; 6 MB of
        # task text should exceed any sane cap for this harness.
        # Raw socket: send headers first. A server that rejects on
        # Content-Length replies 400 immediately (a client still uploading
        # the body may instead see a broken pipe -- noted in the QA
        # report); a server that reads the body first gets the full body.
        import socket
        big = json.dumps({"task": "a" * 6_000_000}).encode()
        host, port = self.server.server_address[:2]
        with socket.create_connection((host, port), timeout=10) as sock:
            sock.sendall(
                b"POST /api/propose HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(big)).encode() + b"\r\n"
                b"Connection: close\r\n\r\n")
            sock.settimeout(3)
            try:
                response = sock.recv(65536)
            except socket.timeout:
                response = b""
            if not response:
                sock.settimeout(10)
                sock.sendall(big)
                chunks = []
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                response = b"".join(chunks)
        status_line = response.split(b"\r\n", 1)[0].decode(errors="replace")
        self.assertIn(" 400", status_line, status_line)

    def test_second_propose_while_running_409(self):
        # Optional per contract, feasible with a slow fake Ollama.
        self.fake.server.delay = 2.0
        results = {}

        def first():
            results["first"] = self.post_json(
                "/api/propose", {"task": "make greet return 2"})

        t = threading.Thread(target=first)
        t.start()
        self.assertTrue(self.fake.server.generate_started.wait(timeout=10),
                        "first propose never reached fake Ollama")
        status, _ = self.post_json("/api/propose", {"task": "another task"})
        self.assertEqual(status, 409)
        t.join(timeout=15)
        self.assertEqual(results["first"][0], 200, results.get("first"))

    def test_unknown_route_404(self):
        status, _ = self.request("GET", "/no-such-route")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
