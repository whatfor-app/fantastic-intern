#!/usr/bin/env python3
"""Fantastic Intern — mini agent harness for a tiny local coder model.

Stdlib only, no pip dependencies. Designed for a production home NAS:
8GB RAM shared with other services, Ollama + Qwen2.5-Coder 3B.

Safety model (the whole point):
- The model only *proposes* plan + edits as JSON. Nothing is written
  until the human taps Approve on the exact diff shown.
- Edits are checkpointed (backup) before applying; one-tap rollback.
- Tests run only from a fixed allowlist, only on explicit tap, no shell.
- Secret files (.env, keys, credentials) are never scanned, never put
  in model context, never editable. Path traversal is rejected.
- Ollama model is never auto-downloaded. Missing model = report only.
- One task at a time; size caps and timeouts everywhere.
"""
import difflib
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "2026.12.24.1"

DEFAULT_OLLAMA_URL = "http://host.docker.internal:11434"
DEFAULT_MODEL = "qwen2.5-coder:3b"
DEFAULT_WORKSPACE = "/workspace"
DEFAULT_PORT = 8766

MAX_BODY_BYTES = 64 * 1024
MAX_TASK_CHARS = 4000
MAX_EDITS = 5
MAX_EDIT_CHARS = 100_000
MAX_READ_BYTES = 256 * 1024
MAX_SCAN_FILES = 5000
MAX_OUTPUT_CHARS = 20_000
CONTEXT_BUDGET_CHARS = 12_000
OLLAMA_TIMEOUT = 300          # 3B on CPU is slow; generous but bounded
TEST_TIMEOUT = 120

IGNORE_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "venv", ".venv", "__pycache__",
    "dist", "build", "target", ".next", ".idea", ".vscode", "vendor",
    ".tox", ".mypy_cache", ".pytest_cache", "coverage", ".terraform",
    ".fantastic-intern", ".ssh", ".aws", ".gnupg",
}
SECRET_EXTS = {".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"}
SECRET_NAME_PREFIXES = ("credentials", "id_rsa", "id_ed25519", "id_ecdsa",
                        "id_dsa")
BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip",
    ".gz", ".tar", ".xz", ".bz2", ".7z", ".exe", ".dll", ".so", ".dylib",
    ".class", ".jar", ".war", ".mp3", ".mp4", ".mov", ".avi", ".woff",
    ".woff2", ".ttf", ".otf", ".eot", ".db", ".sqlite", ".pyc", ".o",
    ".a", ".bin", ".dat", ".parquet", ".npy", ".npz", ".onnx", ".gguf",
}
LANG_BY_EXT = {
    ".py": "Python", ".js": "JavaScript", ".mjs": "JavaScript",
    ".cjs": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript",
    ".jsx": "JavaScript", ".java": "Java", ".go": "Go", ".rs": "Rust",
    ".c": "C", ".h": "C/C++ header", ".cpp": "C++", ".cc": "C++",
    ".hpp": "C++ header", ".cs": "C#", ".rb": "Ruby", ".php": "PHP",
    ".swift": "Swift", ".kt": "Kotlin", ".kts": "Kotlin",
    ".scala": "Scala", ".html": "HTML", ".css": "CSS", ".scss": "CSS",
    ".sql": "SQL", ".sh": "Shell", ".bash": "Shell", ".vue": "Vue",
    ".svelte": "Svelte", ".md": "Markdown", ".json": "JSON",
    ".yml": "YAML", ".yaml": "YAML", ".toml": "TOML", ".xml": "XML",
    ".txt": "Text",
}
MANIFESTS = {
    "package.json", "pyproject.toml", "setup.py", "setup.cfg",
    "requirements.txt", "Pipfile", "Cargo.toml", "go.mod", "pom.xml",
    "build.gradle", "build.gradle.kts", "settings.gradle", "composer.json",
    "Gemfile", "Dockerfile", "docker-compose.yml", "docker-compose.yaml",
    "Makefile", "CMakeLists.txt", "README.md", "tsconfig.json",
}
STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
    "is", "are", "be", "it", "this", "that", "when", "where", "how",
    "fix", "add", "make", "change", "update", "please", "should", "can",
    "we", "i", "you", "my", "our", "into", "from", "not", "no", "yes",
    "code", "file", "files", "function", "bug", "issue", "error",
}

# Fixed allowlist. The model and the UI can only pick an id; argv is ours.
# No shell, ever. Note: tests run inside this container (Python stdlib
# only) — projects needing extra deps will fail honestly, not silently.
ALLOWED_TEST_COMMANDS = {
    "python-unittest": [sys.executable, "-m", "unittest", "discover",
                        "-s", "tests", "-v"],
    "python-unittest-root": [sys.executable, "-m", "unittest", "discover",
                             "-v"],
    "python-syntax-check": [sys.executable, "-m", "compileall", "-q", "."],
}


# ---------------------------------------------------------------- paths
def is_secret_path(rel):
    """True if a workspace-relative path must never be read or edited."""
    parts = [p for p in str(rel).replace("\\", "/").split("/") if p]
    if not parts:
        return True
    if any(p in (".ssh", ".aws", ".gnupg", ".fantastic-intern")
           for p in parts):
        return True
    base = parts[-1].lower()
    if base.startswith(".env"):
        return True
    if base.startswith(SECRET_NAME_PREFIXES):
        return True
    if re.search(r"(?<![a-z])secrets?(?![a-z])", base):
        return True
    if os.path.splitext(base)[1] in SECRET_EXTS:
        return True
    return False


def safe_join(root, rel):
    """Resolve rel inside root or raise ValueError (traversal/secret)."""
    if not rel or not isinstance(rel, str):
        raise ValueError("empty path")
    rel_norm = rel.replace("\\", "/").strip()
    if not rel_norm or rel_norm.startswith("/") or "\x00" in rel_norm:
        raise ValueError("bad path: %r" % rel)
    if is_secret_path(rel_norm):
        raise ValueError("secret path refused: %r" % rel)
    root_abs = os.path.realpath(root)
    dest = os.path.realpath(os.path.join(root_abs, rel_norm))
    if dest != root_abs and not dest.startswith(root_abs + os.sep):
        raise ValueError("path escapes workspace: %r" % rel)
    if dest == root_abs:
        raise ValueError("path is workspace root")
    return dest


def _rel(root, path):
    return os.path.relpath(path, root).replace(os.sep, "/")


def _is_test_file(rel):
    parts = rel.replace("\\", "/").split("/")
    stem = os.path.splitext(parts[-1].lower())[0]
    return (any(p.lower() in ("tests", "test", "__tests__", "spec")
                for p in parts[:-1])
            or stem.startswith("test_") or stem.endswith("_test")
            or stem.endswith(".test") or stem.endswith(".spec"))


# ---------------------------------------------------------------- scan
def scan_workspace(root):
    """Deterministic package map. No model, secrets excluded."""
    root = os.path.realpath(root)
    files, manifests, tests = [], [], []
    languages = Counter()
    total_bytes = 0
    truncated = False
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS
                             and not d.startswith(".env"))
        for name in sorted(filenames):
            rel = _rel(root, os.path.join(dirpath, name))
            if is_secret_path(rel):
                continue
            if len(files) >= MAX_SCAN_FILES:
                truncated = True
                break
            try:
                size = os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                continue
            lang = LANG_BY_EXT.get(os.path.splitext(name)[1].lower(),
                                   "Other")
            files.append({"path": rel, "size": size, "language": lang})
            languages[lang] += 1
            total_bytes += size
            if name in MANIFESTS:
                manifests.append(rel)
            if _is_test_file(rel):
                tests.append(rel)
        if truncated:
            break
    tree = [f["path"] for f in files]
    return {
        "files": files,
        "languages": dict(languages.most_common()),
        "total_files": len(files),
        "total_bytes": total_bytes,
        "tree": tree,
        "manifests": manifests,
        "tests": tests,
        "truncated": truncated,
    }


def keywords(task):
    words = []
    for raw in re.findall(r"[A-Za-z][A-Za-z0-9_]*", task or ""):
        parts = [raw] + re.split(r"_+", raw)
        parts += re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+",
                            raw)
        for part in parts:
            w = part.lower()
            if len(w) >= 3 and w not in STOPWORDS and w not in words:
                words.append(w)
    return words


def _read_text(path, cap=MAX_READ_BYTES):
    with open(path, "rb") as fh:
        data = fh.read(cap + 1)
    if b"\x00" in data[:4096]:
        return None
    return data[:cap].decode("utf-8", errors="replace")


def build_context(root, task, budget_chars=CONTEXT_BUDGET_CHARS):
    """Ranked relevant files within a character budget (~token budget/4)."""
    root = os.path.realpath(root)
    kws = keywords(task)
    scan = scan_workspace(root)
    scored = []
    for entry in scan["files"]:
        rel = entry["path"]
        ext = os.path.splitext(rel)[1].lower()
        if ext in BINARY_EXTS or entry["size"] > MAX_READ_BYTES:
            continue
        score = 0
        low_path = rel.lower()
        for kw in kws:
            if kw in low_path:
                score += 10
        content = None
        if kws:
            try:
                content = _read_text(os.path.join(root, rel))
            except OSError:
                content = None
            if content:
                low = content.lower()
                for kw in kws:
                    score += min(low.count(kw), 20)
        if rel in scan["manifests"]:
            score += 2
        if score > 0 or not kws:
            scored.append((score, rel, content))
    scored.sort(key=lambda t: (-t[0], t[1]))

    chunks, chosen, used = [], [], 0
    header = "Package: %d files, languages %s\nManifests: %s\nTests: %s\n" % (
        scan["total_files"],
        ", ".join("%s:%d" % kv for kv in
                  list(scan["languages"].items())[:6]),
        ", ".join(scan["manifests"][:10]) or "none",
        ", ".join(scan["tests"][:10]) or "none")
    chunks.append(header)
    used += len(header)
    for score, rel, content in scored:
        if used >= budget_chars:
            break
        if content is None:
            try:
                content = _read_text(os.path.join(root, rel)) or ""
            except OSError:
                continue
        room = budget_chars - used
        piece = "\n--- %s ---\n%s\n" % (rel, content[:max(0, room - len(rel) - 10)])
        if len(piece) > room:
            piece = piece[:room]
        if len(piece) < 30:
            break
        chunks.append(piece)
        used += len(piece)
        chosen.append({"path": rel, "score": score})
        if len(chosen) >= 8:
            break
    text = "".join(chunks)[:budget_chars]
    return {"keywords": kws, "files": chosen, "text": text,
            "chars": len(text), "budget_chars": budget_chars,
            "approx_tokens": len(text) // 4}


# ---------------------------------------------------------------- ollama
class OllamaClient:
    """Talks to Ollama HTTP. Never downloads/pulls a model."""

    def __init__(self, base_url=DEFAULT_OLLAMA_URL, model=DEFAULT_MODEL,
                 timeout=OLLAMA_TIMEOUT):
        self.base_url = (base_url or DEFAULT_OLLAMA_URL).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.timeout = timeout

    def _get_json(self, path, timeout):
        req = urllib.request.Request(self.base_url + path,
                                     headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read(1024 * 1024).decode("utf-8",
                                                             "replace"))

    def status(self):
        try:
            data = self._get_json("/api/tags", timeout=min(self.timeout, 10))
        except Exception as exc:  # unreachable is a status, not a crash
            return {"reachable": False, "model_present": False,
                    "models": [], "model": self.model,
                    "ollama_url": self.base_url, "error": str(exc)[:300]}
        models = [m.get("name", "") for m in data.get("models", [])
                  if isinstance(m, dict)]
        present = any(m == self.model or m.split(":")[0] ==
                      self.model.split(":")[0] and
                      (":" not in self.model or m == self.model)
                      for m in models)
        # Exact tag preferred; bare-name match only if user gave no tag.
        if ":" in self.model:
            present = self.model in models
        return {"reachable": True, "model_present": present,
                "models": models, "model": self.model,
                "ollama_url": self.base_url, "error": None}

    def generate(self, prompt):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"num_ctx": 8192, "temperature": 0.2,
                        "num_predict": 2048},
            "keep_alive": "5m",
        }
        req = urllib.request.Request(
            self.base_url + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read(4 * 1024 * 1024).decode("utf-8",
                                                                  "replace"))
        return data.get("response", "")


# ---------------------------------------------------------------- proposal
RULEBOOK = """You are a junior coding intern. Rules:
- One task, one small diff, one file at a time (two only if inseparable).
- Search/read before editing. Never invent files, APIs, or test results.
- Match existing style. No new dependencies. No unrelated refactors.
- If unsure, propose no edits and say why in the plan.
Reply with ONLY a JSON object, no markdown:
{"plan": ["step", "..."],
 "edits": [{"path": "relative/path.py", "find": "exact existing text",
            "replace": "new text"}],
 "test_command": "python-unittest"}
For a brand-new file use {"path": "...", "content": "full file text"}.
"find" must be copied exactly from the context and occur exactly once.
Max 5 edits. Never edit .env, key, credential or secret files.
test_command must be one of: python-unittest, python-unittest-root,
python-syntax-check, or null."""


def parse_proposal(text):
    """Parse + validate model JSON. Raises ValueError on anything unsafe."""
    if not text or not isinstance(text, str):
        raise ValueError("empty model response")
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
    if fence:
        raw = fence.group(1).strip()
    else:
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            raw = raw[start:end + 1]
    try:
        data = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("model did not return valid JSON: %s" % exc)
    if not isinstance(data, dict):
        raise ValueError("proposal is not a JSON object")
    plan = data.get("plan") or []
    if isinstance(plan, str):
        plan = [plan]
    plan = [str(p)[:500] for p in plan if str(p).strip()][:20]
    edits = data.get("edits") or []
    if not isinstance(edits, list):
        raise ValueError("edits is not a list")
    if len(edits) > MAX_EDITS:
        raise ValueError("too many edits (%d > %d)" % (len(edits), MAX_EDITS))
    clean = []
    seen_paths = set()
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("edit is not an object")
        path = edit.get("path")
        if not path or not isinstance(path, str):
            raise ValueError("edit missing path")
        path = path.replace("\\", "/").strip()
        while path.startswith("./"):
            path = path[2:]
        if path.startswith("/") or ".." in path.split("/"):
            raise ValueError("unsafe edit path: %r" % path)
        if is_secret_path(path):
            raise ValueError("secret path refused: %r" % path)
        if path in seen_paths:
            raise ValueError("duplicate edit path: %r" % path)
        seen_paths.add(path)
        has_find = isinstance(edit.get("find"), str) and edit["find"] != ""
        has_content = isinstance(edit.get("content"), str)
        if has_find == has_content:
            raise ValueError(
                "edit for %s needs exactly one of find/content" % path)
        if has_find:
            replace = edit.get("replace")
            if not isinstance(replace, str):
                raise ValueError("edit for %s missing replace" % path)
            if len(edit["find"]) + len(replace) > MAX_EDIT_CHARS:
                raise ValueError("edit too large: %s" % path)
            clean.append({"path": path, "find": edit["find"],
                          "replace": replace})
        else:
            if len(edit["content"]) > MAX_EDIT_CHARS:
                raise ValueError("edit too large: %s" % path)
            clean.append({"path": path, "content": edit["content"]})
    test_command = data.get("test_command")
    if test_command not in ALLOWED_TEST_COMMANDS:
        test_command = None
    return {"plan": plan, "edits": clean, "test_command": test_command}


def _planned_new_content(root, edit):
    """Return (old_text_or_None, new_text) validating against disk."""
    dest = safe_join(root, edit["path"])
    exists = os.path.isfile(dest)
    if "content" in edit:
        if exists:
            old = _read_text(dest)
            if old is None:
                raise ValueError("refusing to overwrite binary: %s"
                                 % edit["path"])
            return old, edit["content"]
        return None, edit["content"]
    if not exists:
        raise ValueError("file not found for edit: %s" % edit["path"])
    old = _read_text(dest)
    if old is None:
        raise ValueError("refusing to edit binary: %s" % edit["path"])
    count = old.count(edit["find"])
    if count == 0:
        raise ValueError("find text not present in %s" % edit["path"])
    if count > 1:
        raise ValueError("find text occurs %d times in %s (need exactly 1)"
                         % (count, edit["path"]))
    return old, old.replace(edit["find"], edit["replace"], 1)


def make_diff(root, edits):
    parts = []
    for edit in edits:
        old, new = _planned_new_content(root, edit)
        old_lines = (old or "").splitlines(keepends=True)
        new_lines = new.splitlines(keepends=True)
        diff = difflib.unified_diff(
            old_lines, new_lines,
            fromfile="a/" + edit["path"], tofile="b/" + edit["path"])
        text = "".join(diff)
        if not text:
            text = "(no change to %s)\n" % edit["path"]
        parts.append(text)
    return "".join(parts) or "(no edits proposed)\n"


# ---------------------------------------------------------------- apply
def _checkpoint_dir(root, checkpoint_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", checkpoint_id or ""):
        raise ValueError("bad checkpoint id")
    return os.path.join(os.path.realpath(root), ".fantastic-intern",
                        "checkpoints", checkpoint_id)


def apply_edits(root, edits):
    """Validate all, checkpoint originals, then write. All-or-nothing
    validation; writes are per-file atomic via temp+rename."""
    root = os.path.realpath(root)
    if not edits:
        raise ValueError("no edits to apply")
    planned = []
    for edit in edits:  # validate everything before touching disk
        old, new = _planned_new_content(root, edit)
        planned.append((edit, old, new))
    checkpoint_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    cdir = _checkpoint_dir(root, checkpoint_id)
    os.makedirs(cdir, exist_ok=True)
    manifest = {"checkpoint_id": checkpoint_id,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "files": []}
    for i, (edit, old, _new) in enumerate(planned):
        entry = {"path": edit["path"], "existed": old is not None}
        if old is not None:
            backup_name = "%d.bak" % i
            with open(os.path.join(cdir, backup_name), "w",
                      encoding="utf-8") as fh:
                fh.write(old)
            entry["backup"] = backup_name
            entry["sha256"] = hashlib.sha256(old.encode()).hexdigest()
        manifest["files"].append(entry)
    with open(os.path.join(cdir, "manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    changed = []
    for edit, _old, new in planned:
        dest = safe_join(root, edit["path"])
        os.makedirs(os.path.dirname(dest) or root, exist_ok=True)
        tmp = dest + ".fi-tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(new)
        os.replace(tmp, dest)
        changed.append(edit["path"])
    return {"checkpoint_id": checkpoint_id, "changed": changed}


def rollback(root, checkpoint_id):
    root = os.path.realpath(root)
    cdir = _checkpoint_dir(root, checkpoint_id)
    manifest_path = os.path.join(cdir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise ValueError("unknown checkpoint: %r" % checkpoint_id)
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    restored, removed = [], []
    for entry in manifest.get("files", []):
        dest = safe_join(root, entry["path"])
        if entry.get("existed"):
            backup = os.path.join(cdir, entry["backup"])
            with open(backup, encoding="utf-8") as fh:
                content = fh.read()
            os.makedirs(os.path.dirname(dest) or root, exist_ok=True)
            tmp = dest + ".fi-tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(content)
            os.replace(tmp, dest)
            restored.append(entry["path"])
        else:
            if os.path.isfile(dest):
                os.remove(dest)
            removed.append(entry["path"])
    return {"checkpoint_id": checkpoint_id, "restored": restored,
            "removed": removed}


# ---------------------------------------------------------------- tests
def run_test(root, command_id, timeout=TEST_TIMEOUT):
    if command_id not in ALLOWED_TEST_COMMANDS:
        raise ValueError("test command not allowlisted: %r" % (command_id,))
    argv = list(ALLOWED_TEST_COMMANDS[command_id])
    if command_id == "python-unittest" and not os.path.isdir(
            os.path.join(os.path.realpath(root), "tests")):
        # No tests/ layout: discover from workspace root instead of
        # failing spuriously on a missing start directory.
        argv = [sys.executable, "-m", "unittest", "discover", "-v"]
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
           "PYTHONDONTWRITEBYTECODE": "1", "HOME": "/tmp"}
    try:
        proc = subprocess.run(argv, cwd=os.path.realpath(root), env=env,
                              capture_output=True, text=True,
                              timeout=timeout)
        output = (proc.stdout or "") + (proc.stderr or "")
        return {"command_id": command_id, "argv": argv,
                "returncode": proc.returncode,
                "output": output[-MAX_OUTPUT_CHARS:], "timed_out": False}
    except subprocess.TimeoutExpired as exc:
        output = ((exc.stdout or b"") if isinstance(exc.stdout, bytes)
                  else (exc.stdout or ""))
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        return {"command_id": command_id, "argv": argv, "returncode": None,
                "output": output[-MAX_OUTPUT_CHARS:], "timed_out": True}


# ---------------------------------------------------------------- notebook
def write_task_state(root, goal, plan=None, done=None, last_test="",
                     next_step=""):
    root = os.path.realpath(root)
    os.makedirs(root, exist_ok=True)
    lines = ["# Task state — the intern's notebook", "",
             "## Goal", str(goal or "")[:1000], "", "## Plan"]
    for step in (plan or []):
        lines.append("- [ ] %s" % str(step)[:500])
    lines += ["", "## Done so far"]
    for item in (done or []):
        lines.append("- %s" % str(item)[:500])
    lines += ["", "## Last test", str(last_test or "")[:2000],
              "", "## Next single step", str(next_step or "")[:1000], ""]
    path = os.path.join(root, "TASK_STATE.md")
    tmp = path + ".fi-tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    os.replace(tmp, path)
    return path


def read_task_state(root):
    path = os.path.join(os.path.realpath(root), "TASK_STATE.md")
    try:
        return _read_text(path) or ""
    except OSError:
        return ""


# ---------------------------------------------------------------- http
UI_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fantastic Intern</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;padding:16px;max-width:720px;
margin-inline:auto;line-height:1.45}
h1{font-size:22px;margin:4px 0} .muted{color:#666;font-size:14px}
textarea{width:100%;box-sizing:border-box;font-size:16px;padding:10px;
border:1px solid #bbb;border-radius:10px}
button{font-size:16px;padding:12px 18px;border:0;border-radius:10px;
background:#111;color:#fff;margin:8px 8px 8px 0}
button.secondary{background:#eee;color:#111}
button:disabled{opacity:.45}
pre{background:#111;color:#e8e8e8;padding:12px;border-radius:10px;
overflow:auto;font-size:13px;white-space:pre-wrap;word-break:break-word}
.card{border:1px solid #ddd;border-radius:12px;padding:14px;margin:14px 0}
select{font-size:16px;padding:10px;border-radius:10px}
</style></head><body>
<h1>Fantastic Intern</h1>
<p class="muted" id="status">Checking Ollama…</p>
<div class="card">
<label for="task"><b>What should the intern do?</b></label>
<textarea id="task" rows="3" maxlength="4000"
 placeholder="e.g. fix the login timeout in auth.py"></textarea>
<button id="ask">Ask intern</button>
<p class="muted">It proposes a diff. Nothing changes until you approve.</p>
</div>
<div class="card" id="proposal" hidden>
<b>Plan</b><ul id="plan"></ul>
<b>Diff</b><pre id="diff"></pre>
<button id="approve">Approve &amp; apply</button>
<button id="reject" class="secondary">Reject</button>
</div>
<div class="card">
<b>Verify</b><br>
<select id="testcmd">
<option value="python-unittest">python-unittest (tests/)</option>
<option value="python-unittest-root">python-unittest (root)</option>
<option value="python-syntax-check">python-syntax-check</option>
</select>
<button id="runtest" class="secondary">Run test</button>
<button id="rollback" class="secondary" hidden>Rollback last apply</button>
<pre id="output" hidden></pre>
</div>
<details class="card"><summary>Package map</summary>
<pre id="scan">…</pre></details>
<details class="card"><summary>Notebook (TASK_STATE.md)</summary>
<pre id="state">…</pre></details>
<script>
let proposalId=null, checkpointId=null;
const $=id=>document.getElementById(id);
async function api(path,body){
  const r=await fetch(path,body?{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body)}:{});
  const d=await r.json().catch(()=>({}));
  if(!r.ok) throw new Error(d.error||('HTTP '+r.status));
  return d;
}
function showOut(t){$('output').hidden=false;$('output').textContent=t;}
async function refresh(){
  try{const s=await api('/api/status');
    $('status').textContent=s.reachable?
      (s.model_present?'Ollama ready · '+s.model:
       'Ollama up, model missing: '+s.model+' (not auto-downloaded)'):
      'Ollama unreachable at '+s.ollama_url;
  }catch(e){$('status').textContent='Status error: '+e.message;}
  try{const sc=await api('/api/scan');
    $('scan').textContent=sc.total_files+' files · '+
      Object.entries(sc.languages).map(([k,v])=>k+':'+v).join(' ')+
      '\\n'+sc.tree.slice(0,200).join('\\n');
  }catch(e){}
  try{const st=await api('/api/state');
    $('state').textContent=st.task_state||'(empty)';
  }catch(e){}
}
$('ask').onclick=async()=>{
  const task=$('task').value.trim(); if(!task) return;
  $('ask').disabled=true; $('ask').textContent='Intern thinking…';
  try{const p=await api('/api/propose',{task});
    proposalId=p.proposal_id;
    $('plan').innerHTML=p.plan.map(x=>'<li></li>').join('');
    [...$('plan').children].forEach((li,i)=>li.textContent=p.plan[i]);
    $('diff').textContent=p.diff;
    if(p.test_command) $('testcmd').value=p.test_command;
    $('proposal').hidden=false;
  }catch(e){showOut('Error: '+e.message);}
  $('ask').disabled=false; $('ask').textContent='Ask intern';
};
$('approve').onclick=async()=>{
  try{const r=await api('/api/apply',{proposal_id:proposalId});
    checkpointId=r.checkpoint_id;
    $('rollback').hidden=false; $('proposal').hidden=true;
    showOut('Applied: '+r.changed.join(', ')+
      '\\nCheckpoint: '+checkpointId+'\\nNow run a test.');
    refresh();
  }catch(e){showOut('Error: '+e.message);}
};
$('reject').onclick=async()=>{
  try{await api('/api/reject',{proposal_id:proposalId});}catch(e){}
  $('proposal').hidden=true; showOut('Rejected. Nothing changed.');
};
$('runtest').onclick=async()=>{
  $('runtest').disabled=true;
  try{const r=await api('/api/test',{command_id:$('testcmd').value});
    showOut(r.command_id+' -> '+(r.timed_out?'TIMEOUT':
      'exit '+r.returncode)+'\\n'+r.output);
  }catch(e){showOut('Error: '+e.message);}
  $('runtest').disabled=false; refresh();
};
$('rollback').onclick=async()=>{
  try{const r=await api('/api/rollback',{checkpoint_id:checkpointId});
    showOut('Rolled back. Restored: '+(r.restored.join(', ')||'none')+
      ' Removed: '+(r.removed.join(', ')||'none'));
    $('rollback').hidden=true; refresh();
  }catch(e){showOut('Error: '+e.message);}
};
refresh();
</script></body></html>
"""


class Harness:
    """Stateful core: one task at a time, proposals held until approved."""

    def __init__(self, workspace, ollama_url=DEFAULT_OLLAMA_URL,
                 model=DEFAULT_MODEL, ollama_timeout=OLLAMA_TIMEOUT):
        self.workspace = os.path.realpath(workspace)
        os.makedirs(self.workspace, exist_ok=True)
        self.ollama = OllamaClient(ollama_url, model,
                                   timeout=ollama_timeout)
        self.lock = threading.Lock()
        self.proposals = {}
        self.last_checkpoint = None

    def propose(self, task):
        task = (task or "").strip()
        if not task:
            raise ValueError("task is empty")
        if len(task) > MAX_TASK_CHARS:
            raise ValueError("task too long")
        if not self.lock.acquire(blocking=False):
            raise BusyError("intern is busy with another task")
        try:
            status = self.ollama.status()
            if not status["reachable"]:
                raise ValueError("Ollama unreachable at %s"
                                 % status["ollama_url"])
            if not status["model_present"]:
                raise ValueError(
                    "model %s not present in Ollama (never auto-downloaded)"
                    % status["model"])
            ctx = build_context(self.workspace, task)
            notebook = read_task_state(self.workspace)[:2000]
            prompt = "%s\n\nNotebook:\n%s\n\nContext:\n%s\n\nTask: %s\n" % (
                RULEBOOK, notebook or "(empty)", ctx["text"], task)
            raw = self.ollama.generate(prompt)
            proposal = parse_proposal(raw)
            diff = make_diff(self.workspace, proposal["edits"])
            proposal_id = uuid.uuid4().hex[:16]
            self.proposals[proposal_id] = {
                "task": task, "plan": proposal["plan"],
                "edits": proposal["edits"],
                "test_command": proposal["test_command"],
                "diff": diff, "status": "pending",
                "context_files": ctx["files"],
            }
            write_task_state(self.workspace, task, proposal["plan"],
                             done=["proposal created, awaiting approval"],
                             next_step="human reviews diff, taps Approve")
            return {"proposal_id": proposal_id, "plan": proposal["plan"],
                    "diff": diff, "edits": [e["path"] for e in
                                            proposal["edits"]],
                    "test_command": proposal["test_command"],
                    "context_files": ctx["files"]}
        finally:
            self.lock.release()

    def apply(self, proposal_id):
        entry = self.proposals.get(proposal_id or "")
        if not entry or entry["status"] != "pending":
            raise ValueError("unknown or already-decided proposal")
        if not entry["edits"]:
            raise ValueError("proposal has no edits")
        result = apply_edits(self.workspace, entry["edits"])
        entry["status"] = "applied"
        self.last_checkpoint = result["checkpoint_id"]
        write_task_state(self.workspace, entry["task"], entry["plan"],
                         done=["applied: " + ", ".join(result["changed"]),
                               "checkpoint " + result["checkpoint_id"]],
                         next_step="run allowlisted test")
        return result

    def reject(self, proposal_id):
        entry = self.proposals.pop(proposal_id or "", None)
        if not entry:
            raise ValueError("unknown proposal")
        return {"rejected": True}

    def test(self, command_id):
        if not self.lock.acquire(blocking=False):
            raise BusyError("intern is busy")
        try:
            result = run_test(self.workspace, command_id)
        finally:
            self.lock.release()
        write_task_state(
            self.workspace, "verify",
            done=["ran %s" % command_id],
            last_test="%s -> %s" % (command_id,
                                    "TIMEOUT" if result["timed_out"]
                                    else "exit %s" % result["returncode"]),
            next_step="done" if result["returncode"] == 0
            else "inspect failure, propose fix")
        return result

    def rollback(self, checkpoint_id):
        result = rollback(self.workspace, checkpoint_id)
        if self.last_checkpoint == checkpoint_id:
            self.last_checkpoint = None
        return result


class BusyError(Exception):
    pass


def make_server(host, port, workspace, ollama_url=DEFAULT_OLLAMA_URL,
                model=DEFAULT_MODEL, ollama_timeout=OLLAMA_TIMEOUT):
    harness = Harness(workspace, ollama_url, model, ollama_timeout)

    class Handler(BaseHTTPRequestHandler):
        server_version = "FantasticIntern/" + VERSION

        def log_message(self, fmt, *args):
            sys.stderr.write("%s %s\n" % (self.address_string(),
                                          fmt % args))

        def _send(self, code, body, content_type="application/json"):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj))

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("bad request size")
            if length > MAX_BODY_BYTES:
                remaining = min(length, 8 * 1024 * 1024)
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                raise ValueError("bad request size")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise ValueError("invalid JSON body")
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self):
            try:
                if self.path == "/":
                    self._send(200, UI_HTML, "text/html; charset=utf-8")
                elif self.path == "/health":
                    self._json(200, {"ok": True, "version": VERSION,
                                     "workspace": harness.workspace})
                elif self.path == "/api/status":
                    self._json(200, harness.ollama.status())
                elif self.path == "/api/scan":
                    self._json(200, scan_workspace(harness.workspace))
                elif self.path == "/api/state":
                    self._json(200, {"task_state":
                                     read_task_state(harness.workspace)})
                else:
                    self._json(404, {"error": "not found"})
            except Exception as exc:
                self._json(500, {"error": str(exc)[:500]})

        def do_POST(self):
            try:
                data = self._read_json()
                if self.path == "/api/propose":
                    self._json(200, harness.propose(data.get("task", "")))
                elif self.path == "/api/apply":
                    self._json(200, harness.apply(data.get("proposal_id")))
                elif self.path == "/api/reject":
                    self._json(200, harness.reject(data.get("proposal_id")))
                elif self.path == "/api/test":
                    self._json(200, harness.test(data.get("command_id")))
                elif self.path == "/api/rollback":
                    self._json(200, harness.rollback(
                        data.get("checkpoint_id")))
                else:
                    self._json(404, {"error": "not found"})
            except BusyError as exc:
                self._json(409, {"error": str(exc)})
            except ValueError as exc:
                self._json(400, {"error": str(exc)[:500]})
            except Exception as exc:
                self._json(500, {"error": str(exc)[:500]})

    server = ThreadingHTTPServer((host, port), Handler)
    server.harness = harness
    return server


def main():
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", DEFAULT_PORT))
    workspace = os.environ.get("WORKSPACE", DEFAULT_WORKSPACE)
    ollama_url = os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL)
    model = os.environ.get("MODEL", DEFAULT_MODEL)
    server = make_server(host, port, workspace, ollama_url, model)
    print("fantastic-intern version %s listening on %s:%d workspace=%s "
          "ollama=%s model=%s" % (VERSION, host, port, workspace,
                                  ollama_url, model), flush=True)
    status = server.harness.ollama.status()
    print("ollama status: reachable=%s model_present=%s models=%s"
          % (status["reachable"], status["model_present"],
             status["models"]), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
