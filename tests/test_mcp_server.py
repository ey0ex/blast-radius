# tests/test_mcp_server.py
from __future__ import annotations

import sys
from pathlib import Path

import anyio
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import TextContent

from blast_radius.formatter import estimate_tokens
from blast_radius.server import TOOL_DESCRIPTION, create_server

SAMPLE_ROOT = Path(__file__).parent / "sample_project"


def test_tool_description_under_50_words() -> None:
    words = TOOL_DESCRIPTION.split()
    assert len(words) < 50


def test_only_one_tool_registered_with_expected_schema() -> None:
    server = create_server(root=SAMPLE_ROOT)

    async def _check() -> None:
        tools = await server.list_tools()
        assert len(tools) == 1
        tool = tools[0]
        assert tool.name == "blast_radius"
        assert tool.description is not None
        assert len(tool.description.split()) < 50
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        props = tool.input_schema.get("properties", {})
        assert set(props.keys()) == {"file", "symbol", "depth"}

    anyio.run(_check)


def test_stdio_end_to_end_roundtrip() -> None:
    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "blast_radius", "--root", str(SAMPLE_ROOT)],
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                tools_result = await session.list_tools()
                assert [t.name for t in tools_result.tools] == ["blast_radius"]

                # Valid call over stdio
                res = await session.call_tool(
                    "blast_radius",
                    {"file": "core.py", "symbol": "compute_price", "depth": 2},
                )
                assert not res.is_error
                text = "\n".join(
                    block.text for block in res.content if isinstance(block, TextContent)
                )
                assert text.startswith("risk: high (")
                assert "GET /api/v1/price" in text
                assert "POST /legacy-quote" in text
                assert "service.py:6 quote_order" in text
                assert "dynamic.py:6 (dynamic getattr)" in text
                assert estimate_tokens(text) <= 300

                # Ambiguous symbol returns single-line error with choices
                err_res = await session.call_tool(
                    "blast_radius",
                    {"file": "ambiguous.py", "symbol": "run"},
                )
                err_text = "\n".join(
                    block.text for block in err_res.content if isinstance(block, TextContent)
                )
                assert "\n" not in err_text
                assert "Alpha.run" in err_text and "Beta.run" in err_text

    anyio.run(_run)
