# blast-radius

Local stdio MCP server for Python that maps what a change could break before you edit a function, class, or method.

Built on the official MCP Python SDK (`mcp >= 2.4`, `MCPServer`), `jedi`, and Python's `ast` module. Read-only, offline, no LLM calls, no database, and never executes target project code.

Part of [0xLab](https://0xlab.vercel.app/releases#blast-radius-v0-1-0).

## Output

```text
risk: high (2 routes reach symbol, 4 callers)
routes: GET /api/v1/price, POST /legacy-quote
callers: flask_app.py:19 legacy_quote, service.py:6 quote_order, api.py:31 get_price (d2), service.py:10 checkout (d2)
tests: tests/test_sample.py::test_compute_price_direct, tests/test_sample.py::test_quote_order, tests/test_sample.py::test_price_route_http
unsure: dynamic.py:6 (dynamic getattr)
```

Responses stay under ~300 tokens, omit empty sections, order highest-impact hits first, and end with `+N more` when truncated. Uncertain matches (`getattr`, `globals()`, unresolved attribute receivers, dotted strings, base-class polymorphic dispatch) are isolated under `unsure` rather than mixed into `callers`. Zero static matches never report a change as safe.

## Install

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

```bash
git clone https://github.com/ey0ex/blast-radius.git
cd blast-radius
uv sync
```

Or install into an existing environment with `pip`:

```bash
pip install -e .
```

## MCP Configuration

Add one entry to your MCP host config (Claude Desktop, Cursor, Claude Code, or any stdio client):

```json
{
  "mcpServers": {
    "blast-radius": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/absolute/path/to/blast-radius",
        "blast-radius",
        "--root",
        "/absolute/path/to/your-python-project"
      ]
    }
  }
}
```

If `--root` is omitted, the server checks `BLAST_RADIUS_ROOT` or walks upward from `file` to the nearest `.git`, `pyproject.toml`, `setup.cfg`, or `setup.py`.

## Tool Reference

The server exposes a single read-only tool:

```text
blast_radius(file, symbol, depth=1)
```

- `file`: path to a `.py` file (relative to project root or absolute).
- `symbol`: `"func"`, `"Class"`, or `"Class.method"`. Duplicate definitions in the same file can be disambiguated with `name@line`.
- `depth`: caller hop depth from `1` to `3` (default `1`). Tests and routes are traced through the call graph even when they sit beyond `depth`.

What it resolves:

- **Callers:** direct and indirect callers up to `depth`, following `from m import f as alias`, variable aliases, re-exports, and inherited method calls while isolating same-named functions in other modules and handling direct/mutual recursion cleanly.
- **Overrides:** direct and transitive subclasses for classes, and overriding methods for `Class.method`.
- **Routes:** FastAPI (`FastAPI`, `APIRouter`, `include_router` prefixes, `Depends`, `add_api_route`) and Flask (`Flask`, `Blueprint`, `register_blueprint` prefixes, `route`/`get`/`post`/..., `add_url_rule`).
- **Tests:** pytest functions, `Test*` / `unittest.TestCase` methods, pytest fixtures (including `conftest.py`), and `TestClient` / `test_client()` calls matching reached routes.
- **Unsure:** `getattr`/`hasattr`/`setattr`, `globals()`/`locals()`/`vars()`, `operator.methodcaller`/`attrgetter`, `eval`/`exec`, string-keyed dispatch, dotted string paths, unresolved `.method()` calls on untyped objects, and polymorphic base-method callers.
- **Errors:** missing files, syntax errors, bad depths, and ambiguous symbols return a single-line error listing valid choices.

## Caching and Layout

Parsed AST facts are cached per file by `(mtime_ns, size)`; subsequent queries re-parse only modified files and invalidate stale Jedi parser entries. `.git`, `venv`, `.venv`, `node_modules`, `build`, `dist`, and cache folders are skipped automatically.

```text
src/blast_radius/
  models.py      data structures for symbols, routes, and results
  cache.py       directory walker and mtime-keyed AST fact extractor
  analyzer.py    Jedi reference resolver, alias expansion, call graph, hierarchy, routes
  formatter.py   risk scoring and 300-token budget formatter
  server.py      MCPServer stdio entrypoint (single blast_radius tool)
```

## Development

```bash
uv run pytest -v
```

The test suite runs against `tests/sample_project` (aliased imports, inheritance, same-named functions, direct and mutual recursion, FastAPI/Flask routes, fixtures, dynamic calls) plus incremental caching, ignored directories, token-cap truncation, no-execution safety, and a live stdio MCP client roundtrip.

## Known Limits

- **Static analysis only:** metaprogramming with runtime-computed names, custom DI containers outside FastAPI `Depends`, and decorators that rewrite call graphs dynamically cannot be proven statically.
- **Local repository scope:** callers in external packages or other repositories are invisible; zero static hits only means nothing was found locally, never that an edit is safe.
- **Duck typing:** untyped parameters calling `.method()` cannot be tied to a single class by Jedi and are reported under `unsure` instead of `callers`.
- **Routing frameworks:** FastAPI and Flask static string paths are supported; Django URL patterns, aiohttp, and dynamically assembled route strings are not parsed.
- **Very large monorepos:** Jedi's project-wide reference search has internal caps and scales with project file count.

## License

[MIT](LICENSE)
