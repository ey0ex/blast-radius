# src/blast_radius/cache.py
from __future__ import annotations

import ast
import io
import os
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from blast_radius.models import (
    AttrCallSite,
    BaseRef,
    CacheStats,
    ClassInfo,
    DynamicRef,
    ImportAlias,
    MountCall,
    ParsedFile,
    RouteEndpoint,
    RouterDef,
    SymbolDef,
    TestHttpCall,
    VarAlias,
)

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "venv",
        ".venv",
        "env",
        ".env",
        "node_modules",
        "build",
        "dist",
        "__pycache__",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".eggs",
        "site-packages",
        ".idea",
        ".vscode",
    }
)

_HTTP_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "delete", "patch", "options", "head", "trace"}
)
_ROUTE_DECORATOR_NAMES: frozenset[str] = _HTTP_METHODS | {"route", "api_route", "websocket"}
_ROOT_MARKERS: tuple[str, ...] = (".git", "pyproject.toml", "setup.cfg", "setup.py")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_DOTTED_PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_REFLECT_FUNCS: frozenset[str] = frozenset({"getattr", "hasattr", "setattr", "delattr"})
_DICT_SCOPE_FUNCS: frozenset[str] = frozenset({"globals", "locals", "vars"})


def is_skipped_dir(name: str) -> bool:
    return name in SKIP_DIRS or name.endswith(".egg-info")


def is_skipped_path(parts: Sequence[str]) -> bool:
    return any(is_skipped_dir(part) for part in parts)


def to_posix_rel(path: Path, root: Path) -> str:
    try:
        rel = path.resolve().relative_to(root.resolve())
        return rel.as_posix()
    except ValueError:
        return path.as_posix()


def discover_project_root(file_path: Path, configured_root: Path | None = None) -> Path:
    resolved = file_path.resolve()
    if configured_root is not None:
        cfg = configured_root.resolve()
        try:
            resolved.relative_to(cfg)
            return cfg
        except ValueError:
            pass
    start = resolved if resolved.is_dir() else resolved.parent
    for candidate in (start, *start.parents):
        if any((candidate / marker).exists() for marker in _ROOT_MARKERS):
            return candidate
    return start


def _find_name_token_pos(
    lines: list[str],
    start_line: int,
    name: str,
    keyword: str,
) -> tuple[int, int]:
    """Find exact (1-indexed line, 0-indexed col) of identifier token after def/class."""
    end_idx = min(len(lines), start_line + 4)
    snippet = "".join(lines[start_line - 1 : end_idx])
    seen_kw = False
    try:
        for tok in tokenize.generate_tokens(io.StringIO(snippet).readline):
            if tok.type == tokenize.NAME:
                if not seen_kw and tok.string == keyword:
                    seen_kw = True
                elif seen_kw and tok.string == name:
                    return (start_line + tok.start[0] - 1, tok.start[1])
    except tokenize.TokenError:
        pass
    # Fallback regex search on start line
    line_text = lines[start_line - 1] if 0 < start_line <= len(lines) else ""
    m = re.search(rf"\b{re.escape(keyword)}\s+({re.escape(name)})\b", line_text)
    if m:
        return (start_line, m.start(1))
    idx = line_text.find(name)
    return (start_line, max(idx, 0))


def _find_token_col_on_lines(
    lines: list[str],
    start_line: int,
    end_line: int,
    token_text: str,
    after: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    snippet = "".join(lines[start_line - 1 : min(len(lines), end_line)])
    try:
        for tok in tokenize.generate_tokens(io.StringIO(snippet).readline):
            if tok.type == tokenize.NAME and tok.string == token_text:
                abs_pos = (start_line + tok.start[0] - 1, tok.start[1])
                if after is None or abs_pos > after:
                    return abs_pos
    except tokenize.TokenError:
        pass
    return None


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _str_list(node: ast.AST | None) -> list[str]:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        out: list[str] = []
        for elt in node.elts:
            val = _const_str(elt)
            if val:
                out.append(val.upper())
        return out
    return []


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _last_name_pos(node: ast.AST, lines: list[str]) -> tuple[int, int]:
    """Return (line, col) of the rightmost identifier in a Name or Attribute node."""
    if isinstance(node, ast.Name):
        return (node.lineno, node.col_offset)
    if isinstance(node, ast.Attribute):
        end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
        end_col = getattr(node, "end_col_offset", None)
        if end_col is not None:
            return (end_line, max(0, end_col - len(node.attr)))
        pos = _find_token_col_on_lines(lines, node.lineno, end_line, node.attr)
        if pos is not None:
            return pos
    return (getattr(node, "lineno", 1), getattr(node, "col_offset", 0))


def _extract_depends_refs(node: ast.AST, lines: list[str]) -> list[tuple[int, int, str]]:
    """Find all Depends(<callable>) references inside an AST subtree."""
    refs: list[tuple[int, int, str]] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn_name = _dotted_name(sub.func) or ""
            if fn_name == "Depends" or fn_name.endswith(".Depends"):
                dep_arg: ast.AST | None = sub.args[0] if sub.args else None
                if dep_arg is None:
                    for kw in sub.keywords:
                        if kw.arg == "dependency":
                            dep_arg = kw.value
                            break
                if dep_arg is not None and isinstance(dep_arg, (ast.Name, ast.Attribute)):
                    name = _dotted_name(dep_arg)
                    if name:
                        line, col = _last_name_pos(dep_arg, lines)
                        refs.append((line, col, name))
    return refs


def _is_test_file(rel_path: str) -> bool:
    p = Path(rel_path)
    name = p.name
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return any(part in ("tests", "test") for part in p.parts[:-1])


def _is_fixture_decorator(dec: ast.AST) -> tuple[bool, str | None]:
    target = dec.func if isinstance(dec, ast.Call) else dec
    dname = _dotted_name(target) or ""
    if dname in ("fixture", "pytest.fixture") or dname.endswith(".fixture"):
        custom_name: str | None = None
        if isinstance(dec, ast.Call):
            for kw in dec.keywords:
                if kw.arg == "name":
                    custom_name = _const_str(kw.value)
        return (True, custom_name)
    return (False, None)


def _extract_usefixtures(decorators: list[ast.expr]) -> list[str]:
    names: list[str] = []
    for dec in decorators:
        if isinstance(dec, ast.Call):
            dname = _dotted_name(dec.func) or ""
            if dname.endswith("usefixtures"):
                for arg in dec.args:
                    val = _const_str(arg)
                    if val:
                        names.append(val)
    return names


def _is_unittest_base(bases: Sequence[BaseRef]) -> bool:
    for b in bases:
        tail = b.expr.rsplit(".", 1)[-1]
        if tail in ("TestCase", "IsolatedAsyncioTestCase"):
            return True
    return False


def _normalize_route_path(path: str) -> str:
    if not path:
        return "/"
    if not path.startswith("/"):
        path = "/" + path
    while "//" in path:
        path = path.replace("//", "/")
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return path


def _parse_route_decorator(
    dec: ast.AST,
    lines: list[str],
) -> tuple[str, tuple[str, ...], str, list[tuple[int, int, str]]] | None:
    if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
        return None
    attr = dec.func.attr
    if attr not in _ROUTE_DECORATOR_NAMES:
        return None
    owner = _dotted_name(dec.func.value)
    if not owner:
        return None
    # Extract path (first positional arg or keyword 'path'/'rule')
    route_path: str | None = _const_str(dec.args[0]) if dec.args else None
    methods: list[str] = []
    deps: list[tuple[int, int, str]] = []
    for kw in dec.keywords:
        if kw.arg in ("path", "rule") and route_path is None:
            route_path = _const_str(kw.value)
        elif kw.arg == "methods":
            methods = _str_list(kw.value)
        elif kw.arg == "dependencies":
            deps.extend(_extract_depends_refs(kw.value, lines))
    if route_path is None:
        return None
    if attr in _HTTP_METHODS:
        resolved_methods = (attr.upper(),)
    elif attr == "websocket":
        resolved_methods = ("WS",)
    else:
        resolved_methods = tuple(methods) if methods else ("GET",)
    return (owner, resolved_methods, route_path, deps)


class _FileExtractor(ast.NodeVisitor):
    def __init__(self, path: Path, rel_path: str, source: str) -> None:
        self.path = path
        self.rel_path = rel_path
        self.source = source
        self.lines = source.splitlines(keepends=True)
        self.is_test_module = _is_test_file(rel_path)

        self.symbols: list[SymbolDef] = []
        self.classes: list[ClassInfo] = []
        self.import_lines: set[int] = set()
        self.import_aliases: list[ImportAlias] = []
        self.var_aliases: list[VarAlias] = []
        self.routers: list[RouterDef] = []
        self.mounts: list[MountCall] = []
        self.routes: list[RouteEndpoint] = []
        self.dynamic_refs: list[DynamicRef] = []
        self.dotted_string_refs: list[tuple[int, str]] = []
        self.attr_calls: list[AttrCallSite] = []
        self.test_http_calls: list[TestHttpCall] = []
        self.has_test_client: bool = False

        self._scope_stack: list[tuple[str, str, bool]] = []  # (kind, name, is_test_cls)
        self._const_str_scopes: list[dict[str, str]] = [{}]

    def _current_qualname(self, name: str) -> str:
        if not self._scope_stack:
            return name
        prefix = ".".join(item[1] for item in self._scope_stack)
        return f"{prefix}.{name}"

    def _current_enclosing(self) -> str | None:
        if not self._scope_stack:
            return None
        return ".".join(item[1] for item in self._scope_stack)

    def _current_test_node_id(self) -> str | None:
        if not self._scope_stack:
            return None
        for sym in reversed(self.symbols):
            if sym.qualname == self._current_enclosing() and sym.is_test and sym.test_node_id:
                return sym.test_node_id
        return None

    def _resolve_const_str(self, node: ast.AST | None) -> str | None:
        s = _const_str(node)
        if s is not None:
            return s
        if isinstance(node, ast.Name):
            for scope in reversed(self._const_str_scopes):
                if node.id in scope:
                    return scope[node.id]
        return None

    def visit_Import(self, node: ast.Import) -> None:
        end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
        for ln in range(node.lineno, end_line + 1):
            self.import_lines.add(ln)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
        for ln in range(node.lineno, end_line + 1):
            self.import_lines.add(ln)
        cursor: tuple[int, int] | None = None
        for alias in node.names:
            if alias.name == "*":
                continue
            orig_pos = _find_token_col_on_lines(self.lines, node.lineno, end_line, alias.name, after=cursor)
            if orig_pos is not None:
                cursor = orig_pos
            if alias.asname:
                as_pos = _find_token_col_on_lines(self.lines, node.lineno, end_line, alias.asname, after=cursor)
                if as_pos is not None:
                    cursor = as_pos
                if orig_pos is not None and as_pos is not None:
                    self.import_aliases.append(
                        ImportAlias(
                            line=orig_pos[0],
                            orig_name=alias.name,
                            orig_col=orig_pos[1],
                            as_name=alias.asname,
                            as_col=as_pos[1],
                            end_line=end_line,
                        )
                    )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        in_function = any(k == "function" for k, _, _ in self._scope_stack)
        qualname = self._current_qualname(node.name)
        name_line, name_col = _find_name_token_pos(self.lines, node.lineno, node.name, "class")
        def_line = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        end_line = getattr(node, "end_lineno", node.lineno) or node.lineno

        bases: list[BaseRef] = []
        for base in node.bases:
            expr = _dotted_name(base)
            if expr:
                bline, bcol = _last_name_pos(base, self.lines)
                bases.append(BaseRef(expr=expr, line=bline, col=bcol))

        is_test_cls = (
            (self.is_test_module and node.name.startswith("Test"))
            or _is_unittest_base(bases)
        )
        parent_class = (
            ".".join(n for k, n, _ in self._scope_stack if k == "class")
            if self._scope_stack and self._scope_stack[-1][0] == "class"
            else None
        )
        sym = SymbolDef(
            file=self.path,
            rel_path=self.rel_path,
            qualname=qualname,
            name=node.name,
            kind="class",
            line=name_line,
            col=name_col,
            def_line=def_line,
            end_line=end_line,
            parent_class=parent_class,
            usefixtures=tuple(_extract_usefixtures(node.decorator_list)),
            is_nested_local=in_function,
        )
        self.symbols.append(sym)
        self.classes.append(ClassInfo(symbol=sym, bases=tuple(bases)))

        self._scope_stack.append(("class", node.name, is_test_cls))
        self._const_str_scopes.append({})
        self.generic_visit(node)
        self._const_str_scopes.pop()
        self._scope_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        in_function = any(k == "function" for k, _, _ in self._scope_stack)
        in_class = bool(self._scope_stack) and self._scope_stack[-1][0] == "class"
        kind = "method" if in_class else "function"
        parent_class = (
            ".".join(n for _, n, _ in self._scope_stack) if in_class else None
        )
        qualname = self._current_qualname(node.name)
        name_line, name_col = _find_name_token_pos(self.lines, node.lineno, node.name, "def")
        def_line = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        end_line = getattr(node, "end_lineno", node.lineno) or node.lineno

        is_test = False
        test_node_id: str | None = None
        if not in_function and node.name.startswith("test_"):
            if not in_class and self.is_test_module:
                is_test = True
                test_node_id = f"{self.rel_path}::{node.name}"
            elif in_class and self._scope_stack[-1][2]:
                is_test = True
                test_node_id = f"{self.rel_path}::{qualname.replace('.', '::')}"

        is_fixture = False
        fixture_name: str | None = None
        for dec in node.decorator_list:
            matched, custom = _is_fixture_decorator(dec)
            if matched:
                is_fixture = True
                fixture_name = custom or node.name
                break

        params = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
        usefixtures = list(_extract_usefixtures(node.decorator_list))

        sym = SymbolDef(
            file=self.path,
            rel_path=self.rel_path,
            qualname=qualname,
            name=node.name,
            kind=kind,
            line=name_line,
            col=name_col,
            def_line=def_line,
            end_line=end_line,
            parent_class=parent_class,
            is_test=is_test,
            test_node_id=test_node_id,
            is_fixture=is_fixture,
            fixture_name=fixture_name,
            param_names=tuple(params),
            usefixtures=tuple(usefixtures),
            is_nested_local=in_function,
        )
        self.symbols.append(sym)

        # Check FastAPI / Flask route decorators
        sig_deps = _extract_depends_refs(node.args, self.lines)
        for dec in node.decorator_list:
            parsed_route = _parse_route_decorator(dec, self.lines)
            if parsed_route is not None:
                owner, methods, rpath, dec_deps = parsed_route
                self.routes.append(
                    RouteEndpoint(
                        owner_var=owner,
                        methods=methods,
                        path=rpath,
                        file=self.path,
                        rel_path=self.rel_path,
                        line=dec.lineno,
                        handler_qualname=qualname,
                        dep_refs=tuple(sig_deps + dec_deps),
                    )
                )

        # Visit decorators in outer scope, body in function scope
        for dec in node.decorator_list:
            self.visit(dec)

        self._scope_stack.append(("function", node.name, False))
        self._const_str_scopes.append({})
        for stmt in node.body:
            self.visit(stmt)
        self._const_str_scopes.pop()
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        # Track constant string locals for intra-scope getattr(obj, var)
        const_val = _const_str(node.value)
        if const_val is not None:
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    self._const_str_scopes[-1][tgt.id] = const_val

        # Track simple variable aliases: alias = target or alias = mod.target
        if isinstance(node.value, (ast.Name, ast.Attribute)):
            rhs_line, rhs_col = _last_name_pos(node.value, self.lines)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    self.var_aliases.append(
                        VarAlias(
                            line=tgt.lineno,
                            target_name=tgt.id,
                            target_col=tgt.col_offset,
                            rhs_line=rhs_line,
                            rhs_col=rhs_col,
                        )
                    )

        # Track FastAPI / APIRouter / Flask / Blueprint instantiation
        if isinstance(node.value, ast.Call):
            ctor = _dotted_name(node.value.func) or ""
            tail = ctor.rsplit(".", 1)[-1]
            if tail in ("FastAPI", "APIRouter", "Flask", "Blueprint"):
                prefix = ""
                deps: list[tuple[int, int, str]] = []
                for kw in node.value.keywords:
                    if kw.arg in ("prefix", "url_prefix"):
                        prefix = _const_str(kw.value) or ""
                    elif kw.arg == "dependencies":
                        deps.extend(_extract_depends_refs(kw.value, self.lines))
                kind_map = {
                    "FastAPI": "fastapi",
                    "APIRouter": "api_router",
                    "Flask": "flask",
                    "Blueprint": "blueprint",
                }
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        self.routers.append(
                            RouterDef(
                                var_name=tgt.id,
                                line=tgt.lineno,
                                col=tgt.col_offset,
                                kind=kind_map[tail],  # type: ignore[arg-type]
                                prefix=prefix,
                                dep_refs=tuple(deps),
                            )
                        )
            elif tail == "TestClient" or ctor.endswith(".test_client"):
                self.has_test_client = True

        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        enclosing = self._current_enclosing()
        fn_name = _dotted_name(node.func) or ""
        tail = fn_name.rsplit(".", 1)[-1]

        if tail == "TestClient" or tail == "test_client":
            self.has_test_client = True

        # 1. Mount calls: app.include_router(router, prefix=...) / app.register_blueprint(bp, url_prefix=...)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("include_router", "register_blueprint"):
            parent_var = _dotted_name(node.func.value)
            router_arg: ast.AST | None = node.args[0] if node.args else None
            prefix = ""
            deps: list[tuple[int, int, str]] = []
            for kw in node.keywords:
                if kw.arg in ("router", "blueprint") and router_arg is None:
                    router_arg = kw.value
                elif kw.arg in ("prefix", "url_prefix"):
                    prefix = _const_str(kw.value) or ""
                elif kw.arg == "dependencies":
                    deps.extend(_extract_depends_refs(kw.value, self.lines))
            if parent_var and router_arg is not None and isinstance(router_arg, (ast.Name, ast.Attribute)):
                rexpr = _dotted_name(router_arg)
                if rexpr:
                    rline, rcol = _last_name_pos(router_arg, self.lines)
                    self.mounts.append(
                        MountCall(
                            parent_var=parent_var,
                            router_line=rline,
                            router_col=rcol,
                            router_expr=rexpr,
                            prefix=prefix,
                            dep_refs=tuple(deps),
                        )
                    )

        # 2. Imperative routes: add_url_rule / add_api_route / add_route
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("add_url_rule", "add_api_route", "add_route"):
            owner = _dotted_name(node.func.value)
            rpath = _const_str(node.args[0]) if node.args else None
            handler_node: ast.AST | None = None
            methods: list[str] = []
            deps = []
            if node.func.attr == "add_url_rule":
                if len(node.args) >= 3:
                    handler_node = node.args[2]
                for kw in node.keywords:
                    if kw.arg == "rule" and rpath is None:
                        rpath = _const_str(kw.value)
                    elif kw.arg == "view_func":
                        handler_node = kw.value
                    elif kw.arg == "methods":
                        methods = _str_list(kw.value)
            else:
                if len(node.args) >= 2:
                    handler_node = node.args[1]
                for kw in node.keywords:
                    if kw.arg == "path" and rpath is None:
                        rpath = _const_str(kw.value)
                    elif kw.arg in ("endpoint", "route"):
                        handler_node = kw.value
                    elif kw.arg == "methods":
                        methods = _str_list(kw.value)
                    elif kw.arg == "dependencies":
                        deps.extend(_extract_depends_refs(kw.value, self.lines))
            if owner and rpath is not None and handler_node is not None and isinstance(handler_node, (ast.Name, ast.Attribute)):
                hline, hcol = _last_name_pos(handler_node, self.lines)
                self.routes.append(
                    RouteEndpoint(
                        owner_var=owner,
                        methods=tuple(methods) if methods else ("GET",),
                        path=rpath,
                        file=self.path,
                        rel_path=self.rel_path,
                        line=node.lineno,
                        handler_qualname=None,
                        handler_ref=(hline, hcol),
                        dep_refs=tuple(deps),
                    )
                )

        # 3. Dynamic reflection: getattr / hasattr / setattr / delattr
        if fn_name in _REFLECT_FUNCS and len(node.args) >= 2:
            attr_name = self._resolve_const_str(node.args[1])
            if attr_name:
                self.dynamic_refs.append(
                    DynamicRef(
                        file=self.path,
                        rel_path=self.rel_path,
                        line=node.lineno,
                        target_name=attr_name,
                        reason=f"dynamic {fn_name}",
                        enclosing_qualname=enclosing,
                    )
                )

        # 4. operator.methodcaller("name") / operator.attrgetter("name")
        if tail in ("methodcaller", "attrgetter") and node.args:
            attr_name = self._resolve_const_str(node.args[0])
            if attr_name:
                for part in attr_name.split("."):
                    if part:
                        self.dynamic_refs.append(
                            DynamicRef(
                                file=self.path,
                                rel_path=self.rel_path,
                                line=node.lineno,
                                target_name=part,
                                reason=f"dynamic {tail}",
                                enclosing_qualname=enclosing,
                            )
                        )

        # 5. monkeypatch.setattr(obj, "name", ...) or unittest.mock.patch("pkg.mod.name")
        if isinstance(node.func, ast.Attribute) and node.func.attr == "setattr" and len(node.args) >= 2:
            s_arg = self._resolve_const_str(node.args[1])
            if s_arg:
                self.dynamic_refs.append(
                    DynamicRef(
                        file=self.path,
                        rel_path=self.rel_path,
                        line=node.lineno,
                        target_name=s_arg,
                        reason="dynamic setattr",
                        enclosing_qualname=enclosing,
                    )
                )
        if (fn_name == "patch" or fn_name.endswith(".patch") or fn_name.endswith(".patch.object")) and node.args:
            if fn_name.endswith(".object") and len(node.args) >= 2:
                s_arg = self._resolve_const_str(node.args[1])
                if s_arg:
                    self.dynamic_refs.append(
                        DynamicRef(
                            file=self.path,
                            rel_path=self.rel_path,
                            line=node.lineno,
                            target_name=s_arg,
                            reason="dynamic patch.object",
                            enclosing_qualname=enclosing,
                        )
                    )
            else:
                target_str = self._resolve_const_str(node.args[0])
                if target_str and "." in target_str:
                    sym_part = target_str.rsplit(".", 1)[-1]
                    self.dynamic_refs.append(
                        DynamicRef(
                            file=self.path,
                            rel_path=self.rel_path,
                            line=node.lineno,
                            target_name=sym_part,
                            reason="dynamic patch target",
                            enclosing_qualname=enclosing,
                        )
                    )

        # 6. globals().get("name") / locals().get("name") / vars(...).get("name")
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Call)
            and (_dotted_name(node.func.value.func) or "") in _DICT_SCOPE_FUNCS
            and node.args
        ):
            scope_fn = _dotted_name(node.func.value.func) or "globals"
            key_str = self._resolve_const_str(node.args[0])
            if key_str:
                self.dynamic_refs.append(
                    DynamicRef(
                        file=self.path,
                        rel_path=self.rel_path,
                        line=node.lineno,
                        target_name=key_str,
                        reason=f"dynamic {scope_fn}",
                        enclosing_qualname=enclosing,
                    )
                )

        # 7. eval("...") / exec("...")
        if fn_name in ("eval", "exec") and node.args:
            code_str = self._resolve_const_str(node.args[0])
            if code_str:
                for ident in set(_IDENT_RE.findall(code_str)):
                    self.dynamic_refs.append(
                        DynamicRef(
                            file=self.path,
                            rel_path=self.rel_path,
                            line=node.lineno,
                            target_name=ident,
                            reason=f"dynamic {fn_name}",
                            enclosing_qualname=enclosing,
                        )
                    )

        # 8. String-keyed dispatch call: registry["name"](...) or globals()["name"](...)
        if isinstance(node.func, ast.Subscript):
            key_str = self._resolve_const_str(node.func.slice)
            if key_str and key_str.isidentifier():
                reason = "dynamic dispatch"
                if isinstance(node.func.value, ast.Call):
                    sfn = _dotted_name(node.func.value.func) or ""
                    if sfn in _DICT_SCOPE_FUNCS:
                        reason = f"dynamic {sfn}"
                self.dynamic_refs.append(
                    DynamicRef(
                        file=self.path,
                        rel_path=self.rel_path,
                        line=node.lineno,
                        target_name=key_str,
                        reason=reason,
                        enclosing_qualname=enclosing,
                    )
                )

        # 9. Attribute calls for unresolved-type fallback (obj.method(...))
        if isinstance(node.func, ast.Attribute):
            aline, acol = _last_name_pos(node.func, self.lines)
            self.attr_calls.append(
                AttrCallSite(
                    line=aline,
                    col=acol,
                    attr=node.func.attr,
                    enclosing_qualname=enclosing,
                )
            )
            # Test HTTP client calls inside test functions: client.get("/path")
            if node.func.attr in _HTTP_METHODS and node.args:
                test_nid = self._current_test_node_id()
                if test_nid is not None:
                    raw_path = self._resolve_const_str(node.args[0])
                    if raw_path and raw_path.startswith("/"):
                        self.test_http_calls.append(
                            TestHttpCall(
                                test_node_id=test_nid,
                                rel_path=self.rel_path,
                                line=node.lineno,
                                method=node.func.attr.upper(),
                                path=raw_path.split("?", 1)[0],
                                is_dynamic=False,
                            )
                        )

        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and "." in node.value and len(node.value) <= 120:
            if _DOTTED_PATH_RE.match(node.value):
                self.dotted_string_refs.append((node.lineno, node.value))

    def visit_Subscript(self, node: ast.Subscript) -> None:
        # Catch globals()["name"] / locals()["name"] / vars(...)["name"] even if not immediately called
        if isinstance(node.value, ast.Call):
            sfn = _dotted_name(node.value.func) or ""
            if sfn in _DICT_SCOPE_FUNCS:
                key_str = self._resolve_const_str(node.slice)
                if key_str and key_str.isidentifier():
                    self.dynamic_refs.append(
                        DynamicRef(
                            file=self.path,
                            rel_path=self.rel_path,
                            line=node.lineno,
                            target_name=key_str,
                            reason=f"dynamic {sfn}",
                            enclosing_qualname=self._current_enclosing(),
                        )
                    )
        self.generic_visit(node)


def parse_python_file(path: Path, root: Path, mtime_ns: int, size: int) -> ParsedFile:
    rel_path = to_posix_rel(path, root)
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return ParsedFile(
            path=path,
            rel_path=rel_path,
            mtime_ns=mtime_ns,
            size=size,
            source=source,
            syntax_error=f"line {exc.lineno or 1}: {exc.msg}",
        )

    extractor = _FileExtractor(path=path, rel_path=rel_path, source=source)
    extractor.visit(tree)

    # Deduplicate dynamic refs on same (line, target_name, reason)
    seen_dyn: set[tuple[int, str, str]] = set()
    dedup_dyn: list[DynamicRef] = []
    for d in extractor.dynamic_refs:
        k = (d.line, d.target_name, d.reason)
        if k not in seen_dyn:
            seen_dyn.add(k)
            dedup_dyn.append(d)

    return ParsedFile(
        path=path,
        rel_path=rel_path,
        mtime_ns=mtime_ns,
        size=size,
        source=source,
        symbols=extractor.symbols,
        classes=extractor.classes,
        import_lines=extractor.import_lines,
        import_aliases=extractor.import_aliases,
        var_aliases=extractor.var_aliases,
        routers=extractor.routers,
        mounts=extractor.mounts,
        routes=extractor.routes,
        dynamic_refs=dedup_dyn,
        dotted_string_refs=extractor.dotted_string_refs,
        attr_calls=extractor.attr_calls,
        test_http_calls=extractor.test_http_calls,
        has_test_client=extractor.has_test_client,
    )


class ProjectCache:
    """Caches parsed AST facts per project file; re-parses only modified files."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.files: dict[Path, ParsedFile] = {}
        self.stats = CacheStats()

    def refresh(self) -> set[Path]:
        """Scan project tree, parse only new/modified .py files, prune deleted ones."""
        seen: set[Path] = set()
        changed: set[Path] = set()
        parsed_this_refresh: list[str] = []

        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if not is_skipped_dir(d)]
            for fname in filenames:
                if not fname.endswith(".py"):
                    continue
                fpath = (Path(dirpath) / fname).resolve()
                seen.add(fpath)
                try:
                    st = fpath.stat()
                except OSError:
                    continue
                cached = self.files.get(fpath)
                if cached is not None and cached.mtime_ns == st.st_mtime_ns and cached.size == st.st_size:
                    self.stats.cache_hits += 1
                    continue
                parsed = parse_python_file(fpath, self.root, st.st_mtime_ns, st.st_size)
                self.files[fpath] = parsed
                self.stats.cache_misses += 1
                self.stats.parse_count += 1
                parsed_this_refresh.append(parsed.rel_path)
                changed.add(fpath)

        deleted = set(self.files.keys()) - seen
        for dpath in deleted:
            del self.files[dpath]
            changed.add(dpath)

        self.stats.last_parsed_files = parsed_this_refresh
        return changed

    def get_file(self, path: Path) -> ParsedFile | None:
        return self.files.get(path.resolve())
