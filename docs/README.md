# docs/

Start with the top-level [README](../README.md). Two pages here are for users:

- [engine.md](engine.md): the full documentation. Every option, the Web UI, the library, the
  design, and all measurements.
- [example-runs.md](example-runs.md): seven complete runs with a small local model, mistakes
  included.

[images/](images/) has the pictures of the README. The PyPI page of a release keeps loading them from
`main`, so a picture that changes keeps its name, and none is removed.

The other files are **internal design and build records**.

## docs/claude-code-live-gate.md

A standalone note on the live Claude Code plan-gate (`verify_claude_plan_gate` in
`src/volante/bootstrap.py`).

## docs/p0-p1-review-2026-07-26.md

The professional product/engineering audit, completion matrix, validation evidence,
residual risks, and recommended P2 priorities for the P0/P1 hardening sprint.

## docs/benchmark-story.md

The one concrete benchmark story (2026-08-14): which model answers matters more than
any orchestration (measured on `resolve`: 0.497 → 0.958 by model swap alone), the
three-arm verdict and its limits, the five numbers the project had to correct
downward, the gaps still unmeasured (aggregated latency, wider inventory), and the
60-second demo script every number maps to. All figures cite `eval/artifacts/README.md`,
except those of the last scene: the comparison of January 2027, with current models, is in
`eval/artifacts/2027-01/README.md`.

## docs/release-checklist.md

The coordinated version bump (P2#6): every surface that names the version — Python
package, Smithery pin, MCP registry pin, manifest, plugin, READMEs, changelog, tag — plus
the fresh build/smoke-install/registry-validation sequence.

---

None of these records is required reading to use Volante.
