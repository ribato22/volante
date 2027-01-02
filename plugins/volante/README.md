# Volante — Claude Code plugin

Bundles the [Volante](https://github.com/ribato22/volante) MCP server and a slash command
so Claude Code can hand a goal to whichever of your configured models is predicted to fit
it best.

## Install

```
/plugin marketplace add ribato22/volante
/plugin install volante@volante
```

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/) on your PATH (the plugin launches the
server with `uvx`, which fetches the pinned `volante[mcp]==0.12.1` package from
PyPI on first use), and at least one provider configured in your environment (e.g.
`CLAUDE_CODE_ENABLED=1`, `CODEX_ENABLED=1`, `ANTHROPIC_API_KEY`, or an
`OPENAI_COMPAT_*` endpoint — see the
[main README](https://github.com/ribato22/volante#connect-your-models)).

## What it adds

- **MCP server `volante`** exposing the `volante_run(goal, prefer?, verify?, orchestrate?)`
  tool. It routes the goal to one of your models, answers in one call, and returns the answer
  plus a cash/plan-credit cost footer. A second call follows only when a Python file in the answer
  does not parse. `verify: true` also runs checks derived from the goal against the answer.
  `orchestrate: true` plans a task DAG across your models instead: several calls, and the only way
  to let Volante run code, read a file or fetch a URL.
- **Slash command `/volante:run <goal>`** — a shortcut for handing a goal to `volante_run`.

The server is the same one listed in the [official MCP Registry](https://registry.modelcontextprotocol.io)
as `io.github.ribato22/volante`; installing the plugin is just a one-command way to wire it
into Claude Code.
