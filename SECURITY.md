# Security Policy

Volante is an alpha model-routing and orchestration control plane. Its isolation mechanisms are real
but **deliberately scoped** — read this before running untrusted goals or exposing it to hostile
input.

## Threat model & guarantees

| Surface | Guarantee | Not covered |
|---|---|---|
| Agentic `run_python`, **default** (`VOLANTE_SANDBOX` unset) | Fails closed: Docker is auto-selected when its daemon answers; when none does, `run_python` is **not offered at all** and the planner is told it cannot execute code. An unrecognized `VOLANTE_SANDBOX` value is rejected, never downgraded | Withholding a capability is not a sandbox: it prevents execution rather than containing it |
| Agentic `run_python`, `VOLANTE_SANDBOX=docker` | Real isolation: container, `--network none`, read-only root, `--cap-drop ALL`, `--pids-limit`, non-root user | Requires a trusted Docker daemon — and a trusted IMAGE: the default `python:3.12-slim` is a mutable tag, so a host without it pulls whatever that tag names at the time. Pass `image=` with a `@sha256:` digest, or pre-provision the image, if that boundary matters to you |
| Agentic `run_python`, `VOLANTE_SANDBOX=subprocess` (explicit opt-in) | Protects against *accidents* (own buggy code): process-group kill, `RLIMIT_CPU`, scrubbed env (no `*_API_KEY`). Warns on every start. Refused on Windows, which has no process groups | Not an adversary sandbox — host network and disk remain reachable. You are choosing to run model-generated code with your own access |
| `fetch_url` / `read_file` tools | Host-mediated: domain allowlist / root-confined path, no redirects, size cap, one end-to-end deadline | Prompt-injection containment holds **only** under the Docker sandbox |
| `CODEX_ENABLED=1` (subscription Codex) | Isolated from your Codex config (`--ephemeral`, `--ignore-user-config`, `--ignore-rules`), API keys scrubbed, writes blocked (`--sandbox read-only`) | **Codex runs its own tools.** `read-only` is the policy for executing model-generated shell commands: it stops writes, not reads. Verified live against codex-cli 0.145.0 — a prompt through this exact configuration read a file under `$HOME` and returned its contents, outside `read_file`'s root. `-c sandbox_permissions=[]` does not narrow it. `CLAUDE_CODE_ENABLED=1` has no equivalent gap — that CLI is launched with its tools removed |
| Eval scorer (`score_code`) | Forgery-resistant CHANNEL: process + filesystem separation + nonce-authenticated RPC — a solution cannot forge a result line, and must really compute to pass | Best-effort POSIX: `setsid()` escapes the `killpg` group (the wall-clock timeout still bounds it); not a sandbox for arbitrary hostile code; and since it is not, a solution can READ `eval/tasks.py` out of the repository and hard-code the expected answers. The channel is unforgeable; the benchmark is not cheat-proof |

**Operating assumptions**

- The agentic loop is intended for **self-written goals**, not adversarial input.
- **Never place secrets in model context.** Allowlists and the read-file root are the trust boundary.
- Run adversarial or untrusted goals only under `VOLANTE_SANDBOX=docker` (the deprecated
  `AIORCH_SANDBOX` name is still read as a fallback).
- The default already fails closed: leave `VOLANTE_SANDBOX` unset unless you have decided to accept
  unisolated execution. `VOLANTE_SANDBOX=subprocess` is that decision — it re-enables code execution
  with your own filesystem and network access, and is not equivalent to the old default.

## Supported versions

The `main` branch is the supported version. This is pre-1.0 software; APIs may change.

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Instead, open a private
[GitHub Security Advisory](https://github.com/ribato22/volante/security/advisories/new) with a
description, a reproduction, and the impact. You will get an acknowledgement as soon as possible.
