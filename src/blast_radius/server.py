# src/blast_radius/server.py
from __future__ import annotations

import argparse
import os
from pathlib import Path

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from blast_radius.analyzer import BlastRadiusAnalyzer

TOOL_DESCRIPTION = (
    "Show what could break before editing a Python function, class, or method. "
    "Finds direct/indirect callers (depth 1-3), subclasses/overrides, reaching tests, "
    "FastAPI/Flask routes, and uncertain dynamic matches. Read-only static analysis."
)


def create_server(root: Path | None = None) -> MCPServer:
    """Create the local stdio MCPServer exposing only the blast_radius tool."""
    resolved_root = root.resolve() if root is not None else None
    analyzer = BlastRadiusAnalyzer(root=resolved_root)

    server = MCPServer(
        name="blast-radius",
        version="0.1.0",
        log_level="WARNING",
    )

    @server.tool(
        name="blast_radius",
        title="Blast Radius",
        description=TOOL_DESCRIPTION,
        annotations=ToolAnnotations(
            title="Blast Radius",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        structured_output=False,
    )
    def blast_radius(file: str, symbol: str, depth: int = 1) -> str:
        """Analyze static blast radius of a Python symbol before editing it."""
        return analyzer.analyze_text(file=file, symbol=symbol, depth=depth)

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="blast-radius",
        description="Local stdio MCP server for Python symbol blast-radius analysis.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Default project root directory (falls back to BLAST_RADIUS_ROOT or cwd).",
    )
    args = parser.parse_args(argv)
    env_root = os.environ.get("BLAST_RADIUS_ROOT")
    root = args.root or (Path(env_root) if env_root else None)
    server = create_server(root=root)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
