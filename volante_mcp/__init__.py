"""Volante MCP server — let IDE AI agents hand a goal to your own models.

Run as ``volante-mcp`` (console script) or ``python -m volante_mcp`` (both speak MCP over
stdio). Install the optional dependency with the ``mcp`` extra:
``pip install "volante[mcp]"`` (or ``uv sync --extra mcp`` from a checkout).
"""

from __future__ import annotations

from volante_mcp.server import build_server, format_result, run_goal

__all__ = ["build_server", "run_goal", "format_result", "main"]


def main() -> None:
    """Console entry point (``volante-mcp``): serve the Volante MCP server over stdio.

    FastMCP's stdio transport is what IDE MCP clients (Claude Code, Cursor, VS Code,
    Windsurf) launch and speak to.
    """
    import os

    from volante.cli import _windows_defaults
    from volante.observability import configure_logging

    # An IDE starts this inside the open project, where Windows would look for docker.exe
    # before PATH, and MCP clients read stderr as UTF-8.
    if os.name == "nt":
        _windows_defaults()
    # Honor VOLANTE_LOG so IDE users can raise diagnostics into the MCP "Output" pane
    # (stderr) without editing code; silent by default.
    configure_logging()
    try:
        server = build_server()
    except ImportError as exc:
        # Two very different causes reach here, and telling them apart is the whole
        # point. `mcp` genuinely missing is one. The other is `mcp` installed but
        # INCOMPATIBLE — 2.0.0 removed mcp.server.fastmcp, and the old message sent
        # those users to reinstall an extra they already had, in a loop with no exit.
        try:
            import mcp  # noqa: F401
        except ImportError:
            raise SystemExit(
                "volante-mcp needs the 'mcp' extra. Install it with:\n"
                '  pip install "volante[mcp]"\n'
                "or, from a source checkout:\n"
                "  uv sync --extra mcp"
            ) from exc
        raise SystemExit(
            f"volante-mcp could not start: {exc}\n"
            "The 'mcp' package IS installed, so this is a version incompatibility, "
            "not a missing extra.\n"
            'Volante needs mcp>=1.2,<2 — try:  pip install "mcp<2"'
        ) from exc
    server.run()
