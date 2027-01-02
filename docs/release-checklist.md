# Release checklist

The coordinated version bump the 2026-07-26 audit flagged as P2#6. Every surface that
knows the version is listed; a bump that touches one and misses another ships a broken
pin. `tests/test_distribution_contracts.py` fails for any version or pin that is missed;
the changelog and the tag are checked by nobody until the release runs.

## Surfaces that name the version

| surface | file | what to set to X.Y.Z |
|---|---|---|
| Python package | `src/volante/__init__.py` | `__version__` |
| Smithery | `smithery.yaml` | `volante[mcp]==` pin |
| MCP registry | `server.json` | `version` (two places) and the pin |
| MCPB bundle | `mcpb/manifest.json`, `mcpb/README.md` | `version` and the pins |
| Claude Code plugin | `plugins/volante/.claude-plugin/plugin.json`, `plugins/volante/.mcp.json`, `plugins/volante/README.md` | `version` and the pins |
| README and full documentation | `README.md`, `docs/engine.md` | every `volante[mcp]==` pin |
| Changelog | `CHANGELOG.md` | move `[Unreleased]` to `[X.Y.Z] - <date>`, add an empty `[Unreleased]` |
| Tag | `vX.Y.Z` | push triggers `release.yml` |

## Sequence

1. All checks green: `ruff check`, `ruff format --check`, `mypy`, full `pytest`,
   `git diff --check`.
2. Bump every surface above in ONE commit (`release: X.Y.Z — <summary>`), matching the
   repo's commit style (see `git log --oneline`).
3. Fresh isolated build + smoke install (the audit's residual risk #1):
   - `uvx --from build pyproject-build` (or `uv build`) into an empty output dir;
   - install the wheel into a fresh venv and run a **no-key** end-to-end
     (`python -m volante --help`, a never-called local demo), and the MCPB/plugin
     import check under `volante_mcp/`.
4. Put the release commit on `main` first: the plugin marketplace serves `main`, not the
   tag. Then push the tag. `release.yml` builds, produces PEP 740 attestations, and
   publishes to PyPI via OIDC.
   Verify: `curl https://pypi.org/integrity/volante/X.Y.Z/<filename>/provenance`.
5. Validate the published artifacts: `volante-mcp` registry pin (`server.json`),
   Smithery pin, and the wheel install from PyPI (not the local dist) once surfaced.
6. Check that the weekly CI run is on (`gh workflow list --all`). It is what notices an
   upstream release that breaks fresh installs, and GitHub disables it after 60 days without
   repository activity. `gh workflow enable ci.yml` turns it back on.
