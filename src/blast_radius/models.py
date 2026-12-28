# src/blast_radius/models.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SymbolKind = Literal["function", "class", "method"]
RiskLevel = Literal["low", "medium", "high"]
SymbolKey = tuple[str, str, int]  # (rel_path, qualname, line)


@dataclass(frozen=True)
class SymbolDef:
    file: Path
    rel_path: str
    qualname: str
    name: str
    kind: SymbolKind
    line: int          # 1-indexed line of the identifier name token
    col: int           # 0-indexed column of the identifier name token
    def_line: int      # 1-indexed start line (including decorators)
    end_line: int      # 1-indexed end line
    parent_class: str | None = None
    is_test: bool = False
    test_node_id: str | None = None
    is_fixture: bool = False
    fixture_name: str | None = None
    param_names: tuple[str, ...] = ()
    usefixtures: tuple[str, ...] = ()
    is_nested_local: bool = False

    @property
    def key(self) -> SymbolKey:
        return (self.rel_path, self.qualname, self.line)


@dataclass(frozen=True)
class BaseRef:
    expr: str
    line: int
    col: int


@dataclass(frozen=True)
class ClassInfo:
    symbol: SymbolDef
    bases: tuple[BaseRef, ...] = ()


@dataclass(frozen=True)
class ImportAlias:
    line: int
    orig_name: str
    orig_col: int
    as_name: str
    as_col: int
    end_line: int


@dataclass(frozen=True)
class VarAlias:
    line: int
    target_name: str
    target_col: int
    rhs_line: int
    rhs_col: int


@dataclass(frozen=True)
class RouterDef:
    var_name: str
    line: int
    col: int
    kind: Literal["fastapi", "api_router", "flask", "blueprint"]
    prefix: str = ""
    dep_refs: tuple[tuple[int, int, str], ...] = ()  # (line, col, expr_name)


@dataclass(frozen=True)
class MountCall:
    parent_var: str
    router_line: int
    router_col: int
    router_expr: str
    prefix: str = ""
    dep_refs: tuple[tuple[int, int, str], ...] = ()


@dataclass(frozen=True)
class RouteEndpoint:
    owner_var: str
    methods: tuple[str, ...]
    path: str
    file: Path
    rel_path: str
    line: int
    handler_qualname: str | None
    handler_ref: tuple[int, int] | None = None  # for imperative add_url_rule/add_api_route
    dep_refs: tuple[tuple[int, int, str], ...] = ()


@dataclass(frozen=True)
class DynamicRef:
    file: Path
    rel_path: str
    line: int
    target_name: str
    reason: str
    enclosing_qualname: str | None = None


@dataclass(frozen=True)
class AttrCallSite:
    line: int
    col: int
    attr: str
    enclosing_qualname: str | None = None


@dataclass(frozen=True)
class TestHttpCall:
    test_node_id: str
    rel_path: str
    line: int
    method: str
    path: str
    is_dynamic: bool = False


@dataclass
class ParsedFile:
    path: Path
    rel_path: str
    mtime_ns: int
    size: int
    source: str
    syntax_error: str | None = None
    symbols: list[SymbolDef] = field(default_factory=list)
    classes: list[ClassInfo] = field(default_factory=list)
    import_lines: set[int] = field(default_factory=set)
    import_aliases: list[ImportAlias] = field(default_factory=list)
    var_aliases: list[VarAlias] = field(default_factory=list)
    routers: list[RouterDef] = field(default_factory=list)
    mounts: list[MountCall] = field(default_factory=list)
    routes: list[RouteEndpoint] = field(default_factory=list)
    dynamic_refs: list[DynamicRef] = field(default_factory=list)
    dotted_string_refs: list[tuple[int, str]] = field(default_factory=list)
    attr_calls: list[AttrCallSite] = field(default_factory=list)
    test_http_calls: list[TestHttpCall] = field(default_factory=list)
    has_test_client: bool = False

    def enclosing_at(self, line: int) -> SymbolDef | None:
        """Return innermost function/method/class enclosing 1-indexed line."""
        best: SymbolDef | None = None
        best_span = 10**9
        for sym in self.symbols:
            if sym.def_line <= line <= sym.end_line:
                span = sym.end_line - sym.def_line
                # Prefer innermost; prefer function/method over class on tie
                if span < best_span or (
                    span == best_span and best is not None and best.kind == "class" and sym.kind != "class"
                ):
                    best = sym
                    best_span = span
        return best

    def symbol_by_qualname(self, qualname: str) -> list[SymbolDef]:
        return [s for s in self.symbols if s.qualname == qualname]


@dataclass(frozen=True)
class CallerHit:
    rel_path: str
    line: int
    name: str
    depth: int
    is_test: bool = False
    is_route_handler: bool = False
    enclosing_key: SymbolKey | None = None


@dataclass(frozen=True)
class OverrideHit:
    rel_path: str
    line: int
    name: str
    kind: Literal["subclass", "override"]
    distance: int = 1
    symbol: SymbolDef | None = None


@dataclass(frozen=True)
class RouteHit:
    method: str
    path: str
    rel_path: str
    line: int
    handler: str


@dataclass(frozen=True)
class TestHit:
    node_id: str
    rel_path: str
    line: int


@dataclass(frozen=True)
class UnsureHit:
    rel_path: str
    line: int
    reason: str


@dataclass
class BlastRadiusResult:
    target: SymbolDef
    depth: int
    risk: RiskLevel
    risk_reason: str
    callers: list[CallerHit] = field(default_factory=list)
    overrides: list[OverrideHit] = field(default_factory=list)
    tests: list[TestHit] = field(default_factory=list)
    routes: list[RouteHit] = field(default_factory=list)
    unsure: list[UnsureHit] = field(default_factory=list)


@dataclass
class CacheStats:
    parse_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    last_parsed_files: list[str] = field(default_factory=list)
