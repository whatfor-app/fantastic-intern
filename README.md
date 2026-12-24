# Fantastic Intern — mini agent harness

A tiny harness that gives the local **Qwen2.5-Coder 3B** in Ollama hands —
safely. The model only *proposes* a plan and edits as JSON. You see the
exact diff on your phone. Nothing is written until you tap **Approve**.
Every apply is checkpointed first; one tap rolls back. Tests run only
from a fixed allowlist, only when you tap.

Built for a production home NAS (8GB RAM, CasaOS, Immich/Jellyfin
sharing the box): stdlib-only Python, no pip deps, 256MB / 0.5 CPU cap,
model never auto-downloaded, never loaded until you ask.

## How it works

1. **Status** — checks Ollama reachable + model present (`GET /api/tags`
   only). Missing model is reported, never pulled.
2. **Scan** — deterministic package map of `/workspace`: file tree,
   languages, sizes, manifests, tests. Secrets (`.env*`, `*.pem`,
   `*.key`, `id_rsa*`, `credentials*`, `*secret*`, `.ssh/`) excluded.
3. **Context pack** — files ranked by task keywords, snippets inside a
   ~12k-char (≈3k-token) budget. Secrets never enter context.
4. **Propose** — rulebook (one task, one small diff, never invent) +
   notebook (`TASK_STATE.md`) + context → Ollama `/api/generate`,
   JSON mode. Proposal validated: ≤5 edits, no traversal, no secret
   paths, `find` must occur exactly once.
5. **Approve** — diff shown; apply only on tap. Originals backed up to
   `/workspace/.fantastic-intern/checkpoints/<id>/` with a manifest.
6. **Verify** — allowlisted test commands only
   (`python-unittest`, `python-unittest-root`, `python-syntax-check`),
   no shell, timeout, output capped. Result written to `TASK_STATE.md`.
7. **Rollback** — restores checkpoint, deletes files the apply created.

One task at a time (concurrent propose/test → HTTP 409). Request, task,
edit, file and output size caps throughout. Path traversal and symlink
escape rejected via realpath containment.

## Install — CasaOS tap route

Prerequisite: Ollama running on the NAS with `qwen2.5-coder:3b` already
pulled (check headroom first — loading the 3B takes ~2–3GB; don't ask
the intern while Jellyfin transcodes or Immich indexes).

1. Publish this repo (GitHub Actions builds
   `ghcr.io/whatfor-app/fantastic-intern`, tags `latest` + `sha-<short>`;
   make the package public).
2. CasaOS → Apps → Install a customized app → paste
   `casaos-compose.yml`. For updates pin the immutable `sha-<short>`
   tag — CasaOS restart/`latest` can reuse a cached image.
3. Container runs non-root as uid 1000 (usual CasaOS user) so the
   AppData workspace stays writable; adjust `user:` in the compose
   if `id -u` on the NAS differs.
4. Put a codebase in `/DATA/AppData/fantastic-intern/workspace`
   (that folder is the intern's whole world; it cannot see outside).
5. Open `http://<nas>:8766` on your phone. Status line should say
   "Ollama ready". Type a task, tap **Ask intern**, review diff,
   **Approve & apply**, then **Run test**. Rollback if it broke.

## Config (env)

| Env | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://host.docker.internal:11434` | Ollama on NAS host (compose adds `host-gateway`) |
| `MODEL` | `qwen2.5-coder:3b` | exact Ollama tag; never auto-pulled |
| `WORKSPACE` | `/workspace` | only directory the intern can touch |
| `PORT` | `8766` | UI/API port |
| `HOST` | `0.0.0.0` | bind address (LAN only; do not port-forward) |

## API

`GET /` UI · `GET /health` · `GET /api/status` · `GET /api/scan` ·
`GET /api/state` · `POST /api/propose {task}` ·
`POST /api/apply {proposal_id}` · `POST /api/reject {proposal_id}` ·
`POST /api/test {command_id}` · `POST /api/rollback {checkpoint_id}`

## Honest limits

- A 3B intern is a junior with a rulebook and a map, not a senior.
  Small, well-scoped tasks; you are the reviewer. Two failed fixes =
  stop and think, per the rulebook.
- Tests run inside this container: Python stdlib only. Projects needing
  pip deps / Node / other toolchains will fail their test run honestly;
  extend the allowlist in `app.py` + image if you need more.
- No auth: LAN-only by design. Do not expose port 8766 to the internet.
- Context is keyword-ranked, not embeddings — naming things clearly in
  the task ("fix login timeout in auth.py") helps a lot.
- CPU inference is slow; a proposal can take minutes on a busy NAS.
  `keep_alive` is 5m so the model unloads and frees RAM after.

## Develop / test

```bash
python3 -m unittest discover -s tests -v   # fake Ollama, model never loaded
WORKSPACE=/tmp/demo PORT=8766 python3 app.py
```

Version is stamped in `app.py` (`VERSION`) and the startup log:
`fantastic-intern version <v> listening on ...` followed by
`ollama status: reachable=... model_present=...`.
