# src/blast_radius/analyzer.py
from __future__ import annotations

import re
from collections import deque
from pathlib import Path
from typing import Iterable

import jedi
import jedi.cache
import jedi.inference.references as _jedi_refs
from jedi.api.environment import SameEnvironment

from blast_radius.cache import (
    SKIP_DIRS,
    ProjectCache,
    discover_project_root,
    is_skipped_path,
    to_posix_rel,
)
from blast_radius.formatter import format_result, score_risk
from blast_radius.models import (
    BaseRef,
    BlastRadiusResult,
    CallerHit,
    ClassInfo,
    OverrideHit,
    ParsedFile,
    RouteEndpoint,
    RouteHit,
    SymbolDef,
    SymbolKey,
    TestHit,
    UnsureHit,
)

# Ensure Jedi's project module walker skips all ignored directories (.git, node_modules, build, etc.)
_jedi_refs._IGNORE_FOLDERS = tuple(sorted(set(_jedi_refs._IGNORE_FOLDERS) | SKIP_DIRS))

_MAX_REACH_DEPTH = 6
_ROUTE_PARAM_RE = re.compile(r"\{[^}]+\}|<[^>]+>")


def _normalize_path(*parts: str) -> str:
    segs: list[str] = []
    for p in parts:
        cleaned = p.strip("/")
        if cleaned:
            segs.append(cleaned)
    return "/" + "/".join(segs) if segs else "/"


def _route_path_to_regex(route_path: str) -> re.Pattern[str]:
    norm = _normalize_path(route_path)
    out: list[str] = ["^"]
    pos = 0
    for m in _ROUTE_PARAM_RE.finditer(norm):
        out.append(re.escape(norm[pos : m.start()]))
        out.append(r"[^/]+")
        pos = m.end()
    out.append(re.escape(norm[pos:]))
    out.append("/?$")
    return re.compile("".join(out))


def _invalidate_jedi_cache(changed_paths: set[Path]) -> None:
    if not changed_paths:
        return
    resolved = {p.resolve() for p in changed_paths}
    for grammar_cache in list(jedi.cache.parser_cache.values()):
        if isinstance(grammar_cache, dict):
            for key in list(grammar_cache.keys()):
                try:
                    if Path(key).resolve() in resolved:
                        del grammar_cache[key]
                except OSError:
                    continue


class _ProjectContext:
    """Holds incremental AST cache and safe read-only Jedi project for one root."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.cache = ProjectCache(self.root)
        self.env = SameEnvironment()
        self.jedi_project = self._make_jedi_project()

    def _make_jedi_project(self) -> jedi.Project:
        extra: list[str] = [str(self.root)]
        src_dir = self.root / "src"
        if src_dir.is_dir():
            extra.append(str(src_dir))
        return jedi.Project(
            path=self.root,
            added_sys_path=extra,
            load_unsafe_extensions=False,
            smart_sys_path=True,
        )

    def refresh(self) -> set[Path]:
        changed = self.cache.refresh()
        if changed:
            _invalidate_jedi_cache(changed)
            self.jedi_project = self._make_jedi_project()
        return changed

    def script(self, parsed: ParsedFile) -> jedi.Script:
        return jedi.Script(
            code=parsed.source,
            path=parsed.path,
            project=self.jedi_project,
            environment=self.env,
        )

    def in_project(self, path: Path | None) -> Path | None:
        if path is None:
            return None
        try:
            resolved = path.resolve()
            rel = resolved.relative_to(self.root)
        except (ValueError, OSError):
            return None
        if is_skipped_path(rel.parts):
            return None
        return resolved


class BlastRadiusAnalyzer:
    """Static read-only impact analyzer using Jedi references + AST facts."""

    def __init__(self, root: Path | None = None) -> None:
        self.configured_root = root.resolve() if root is not None else None
        self._contexts: dict[Path, _ProjectContext] = {}

    def get_context(self, root: Path) -> _ProjectContext:
        resolved = root.resolve()
        ctx = self._contexts.get(resolved)
        if ctx is None:
            ctx = _ProjectContext(resolved)
            self._contexts[resolved] = ctx
        return ctx

    def analyze_text(self, file: str, symbol: str, depth: int = 1, max_tokens: int = 300) -> str:
        outcome = self.analyze(file=file, symbol=symbol, depth=depth)
        if isinstance(outcome, str):
            return outcome
        return format_result(outcome, max_tokens=max_tokens)

    def analyze(self, file: str, symbol: str, depth: int = 1) -> BlastRadiusResult | str:
        # 1. Validate depth
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1 or depth > 3:
            return f"error: depth must be 1, 2, or 3 (got {depth})"

        file_arg = file.strip()
        symbol_arg = symbol.strip()
        if not file_arg:
            return "error: file path is required"
        if not symbol_arg:
            return "error: symbol name is required"

        # 2. Resolve file & project root
        raw_path = Path(file_arg)
        if raw_path.is_absolute():
            candidate_path = raw_path.resolve()
            project_root = discover_project_root(candidate_path, self.configured_root)
        else:
            base_root = self.configured_root or Path.cwd().resolve()
            candidate_path = (base_root / raw_path).resolve()
            project_root = discover_project_root(candidate_path, base_root)

        ctx = self.get_context(project_root)
        ctx.refresh()

        if not candidate_path.exists() or not candidate_path.is_file():
            suggestions = self._suggest_files(ctx, file_arg)
            if suggestions:
                return f"error: file not found: {file_arg}; choices: {', '.join(suggestions)}"
            return f"error: file not found: {file_arg}"

        if candidate_path.suffix != ".py":
            return f"error: not a Python file: {file_arg}"

        parsed = ctx.cache.get_file(candidate_path)
        if parsed is None:
            return f"error: file is inside an ignored directory or outside project: {file_arg}"

        if parsed.syntax_error:
            return f"error: syntax error in {parsed.rel_path} ({parsed.syntax_error})"

        # 3. Resolve symbol in target file
        target_or_err = self._resolve_symbol(parsed, symbol_arg)
        if isinstance(target_or_err, str):
            return target_or_err
        target = target_or_err

        # 4. Build route index & subclass/override info
        route_index = self._build_route_index(ctx)
        overrides, subclass_syms, base_method_syms = self._find_overrides_and_hierarchy(ctx, target)

        # 5. Traverse caller graph (user depth for callers, deeper reach for tests/routes)
        callers, reached_keys, confirmed_positions, direct_caller_keys = self._trace_call_graph(
            ctx=ctx,
            target=target,
            depth=depth,
            subclass_syms=subclass_syms,
            handler_to_routes=route_index["handler_to_routes"],
        )

        # 6. Collect routes reaching target (via handler or Depends)
        routes = self._collect_routes(reached_keys, route_index)

        # 7. Collect tests reaching target (direct, transitive, via fixtures, or HTTP TestClient)
        tests, http_unsure = self._collect_tests(
            ctx=ctx,
            reached_keys=reached_keys,
            routes=routes,
        )

        # 8. Collect uncertain references (dynamic reflection, unresolved attr calls, base dispatch)
        unsure = self._collect_unsure(
            ctx=ctx,
            target=target,
            confirmed_positions=confirmed_positions,
            base_method_syms=base_method_syms,
            extra_unsure=http_unsure,
            callers=callers,
            tests=tests,
            direct_caller_keys=direct_caller_keys,
        )

        # 9. Sort everything most-important-first and score risk
        callers.sort(key=lambda c: (c.depth, not c.is_route_handler, c.rel_path, c.line, c.name))
        overrides.sort(key=lambda o: (o.distance, o.rel_path, o.line, o.name))
        routes.sort(key=lambda r: (r.path, r.method, r.rel_path, r.line))
        tests.sort(key=lambda t: (t.rel_path, t.line, t.node_id))
        unsure.sort(key=lambda u: (u.rel_path, u.line, u.reason))

        risk, risk_reason = score_risk(callers, overrides, tests, routes, unsure)
        return BlastRadiusResult(
            target=target,
            depth=depth,
            risk=risk,
            risk_reason=risk_reason,
            callers=callers,
            overrides=overrides,
            tests=tests,
            routes=routes,
            unsure=unsure,
        )

    def _suggest_files(self, ctx: _ProjectContext, missing: str) -> list[str]:
        needle = Path(missing).name.lower()
        stem = Path(missing).stem.lower()
        exact_name: list[str] = []
        partial: list[str] = []
        for parsed in ctx.cache.files.values():
            fname = parsed.path.name.lower()
            if fname == needle:
                exact_name.append(parsed.rel_path)
            elif stem and stem in parsed.rel_path.lower():
                partial.append(parsed.rel_path)
        choices = sorted(exact_name) + sorted(partial)
        if len(choices) > 6:
            return choices[:6] + [f"+{len(choices) - 6} more"]
        return choices

    def _resolve_symbol(self, parsed: ParsedFile, symbol: str) -> SymbolDef | str:
        req_line: int | None = None
        base_sym = symbol
        if "@" in symbol:
            left, right = symbol.rsplit("@", 1)
            if right.isdigit():
                base_sym = left.strip()
                req_line = int(right)

        if req_line is not None:
            line_matches = [
                s for s in parsed.symbols
                if s.qualname == base_sym and (s.line == req_line or s.def_line == req_line)
            ]
            if len(line_matches) == 1:
                return line_matches[0]

        exact = [s for s in parsed.symbols if s.qualname == base_sym]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            choices = ", ".join(f"{m.qualname}@{m.line}" for m in exact[:8])
            extra = f", +{len(exact) - 8} more" if len(exact) > 8 else ""
            return f"error: ambiguous symbol '{symbol}' in {parsed.rel_path}; choices: {choices}{extra}"

        # No exact qualname match; check short-name matches if unqualified
        if "." not in base_sym:
            short_matches = [s for s in parsed.symbols if s.name == base_sym]
            if len(short_matches) > 1:
                seen_q: dict[str, int] = {}
                for m in short_matches:
                    seen_q[m.qualname] = seen_q.get(m.qualname, 0) + 1
                labels = [
                    f"{m.qualname}@{m.line}" if seen_q[m.qualname] > 1 else m.qualname
                    for m in short_matches[:8]
                ]
                extra = f", +{len(short_matches) - 8} more" if len(short_matches) > 8 else ""
                return f"error: ambiguous symbol '{symbol}' in {parsed.rel_path}; choices: {', '.join(labels)}{extra}"
            if len(short_matches) == 1:
                m = short_matches[0]
                return f"error: symbol '{symbol}' not found at module level in {parsed.rel_path}; choices: {m.qualname}"

        # Symbol not found at all -> list available symbols
        available = [s.qualname for s in parsed.symbols if not s.is_nested_local]
        if not available:
            return f"error: symbol '{symbol}' not found in {parsed.rel_path} (no symbols defined)"
        shown = available[:8]
        extra = f", +{len(available) - 8} more" if len(available) > 8 else ""
        return f"error: symbol '{symbol}' not found in {parsed.rel_path}; choices: {', '.join(shown)}{extra}"

    def _find_references_for_symbol(
        self,
        ctx: _ProjectContext,
        sym: SymbolDef,
    ) -> list[tuple[ParsedFile, int, int, bool]]:
        """Return deduplicated list of (parsed_file, line, col, is_import_line) referencing sym."""
        seeds: deque[tuple[Path, int, int]] = deque([(sym.file, sym.line, sym.col)])
        visited_seeds: set[tuple[Path, int, int]] = {(sym.file, sym.line, sym.col)}
        alias_def_positions: set[tuple[Path, int, int]] = set()
        raw_hits: dict[tuple[Path, int, int], tuple[ParsedFile, int, int, bool]] = {}

        while seeds:
            s_file, s_line, s_col = seeds.popleft()
            s_parsed = ctx.cache.get_file(s_file)
            if s_parsed is None or s_parsed.syntax_error:
                continue
            try:
                script = ctx.script(s_parsed)
                refs = script.get_references(
                    line=s_line,
                    column=s_col,
                    include_builtins=False,
                    scope="project",
                )
            except Exception:
                continue

            for ref in refs:
                ref_path = ctx.in_project(ref.module_path)
                if ref_path is None:
                    continue
                ref_parsed = ctx.cache.get_file(ref_path)
                if ref_parsed is None or ref_parsed.syntax_error:
                    continue
                if ref.line is None or ref.column is None:
                    continue

                # Skip target's own definition token
                if ref_path == sym.file and ref.line == sym.line and ref.column == sym.col:
                    continue

                pos = (ref_path, ref.line, ref.column)
                is_imp = ref.line in ref_parsed.import_lines

                # Expand aliased imports: `from mod import sym as alias` -> follow `alias`
                if is_imp:
                    for ia in ref_parsed.import_aliases:
                        if (
                            ia.line <= ref.line <= ia.end_line
                            and ia.orig_name == ref.name
                            and (ia.line != ref.line or abs(ia.orig_col - ref.column) <= 1)
                        ):
                            alias_seed = (ref_path, ia.line, ia.as_col)
                            alias_def_positions.add(alias_seed)
                            if alias_seed not in visited_seeds:
                                visited_seeds.add(alias_seed)
                                seeds.append(alias_seed)

                # Expand simple variable aliases: `alias = sym` -> follow `alias`
                for va in ref_parsed.var_aliases:
                    if va.rhs_line == ref.line and abs(va.rhs_col - ref.column) <= 1:
                        alias_seed = (ref_path, va.line, va.target_col)
                        alias_def_positions.add(alias_seed)
                        if alias_seed not in visited_seeds:
                            visited_seeds.add(alias_seed)
                            seeds.append(alias_seed)

                raw_hits[pos] = (ref_parsed, ref.line, ref.column, is_imp)

        # Remove pure alias binding target tokens on import lines
        filtered: list[tuple[ParsedFile, int, int, bool]] = []
        non_import_files: set[Path] = {
            pf.path for pos, (pf, _, _, is_imp) in raw_hits.items()
            if not is_imp and pos not in alias_def_positions
        }
        for pos, (pf, ln, col, is_imp) in raw_hits.items():
            if is_imp:
                # Suppress pure import line if the file actually uses the symbol or re-exports it elsewhere
                if pf.path in non_import_files or pos in alias_def_positions:
                    continue
                # Suppress import line if an alias from this import produced downstream uses
                if any(
                    ia.line <= ln <= ia.end_line and (pf.path, ia.line, ia.as_col) in visited_seeds
                    for ia in pf.import_aliases
                ):
                    continue
                # Keep import-only reference only for __init__.py re-exports or module-level imports
                # with no usage in the same file (can break if symbol is removed/renamed).
                filtered.append((pf, ln, col, True))
            else:
                filtered.append((pf, ln, col, False))

        return filtered

    def _resolve_jedi_goto_symbol(
        self,
        ctx: _ProjectContext,
        parsed: ParsedFile,
        line: int,
        col: int,
    ) -> list[SymbolDef]:
        try:
            script = ctx.script(parsed)
            defs = script.goto(line=line, column=col, follow_imports=True)
        except Exception:
            return []
        out: list[SymbolDef] = []
        for d in defs:
            dpath = ctx.in_project(d.module_path)
            if dpath is None or d.line is None:
                continue
            dparsed = ctx.cache.get_file(dpath)
            if dparsed is None:
                continue
            for s in dparsed.symbols:
                if s.line == d.line and s.name == d.name:
                    out.append(s)
                    break
        return out

    def _find_overrides_and_hierarchy(
        self,
        ctx: _ProjectContext,
        target: SymbolDef,
    ) -> tuple[list[OverrideHit], list[SymbolDef], list[SymbolDef]]:
        """Find subclasses (for Class) or overriding methods + ancestor base methods (for Class.method)."""
        if target.kind == "function":
            return ([], [], [])

        target_parsed = ctx.cache.get_file(target.file)
        if target_parsed is None:
            return ([], [], [])

        # Determine owning class symbol
        if target.kind == "class":
            owner_cls = target
        else:
            if not target.parent_class:
                return ([], [], [])
            owner_matches = [
                s for s in target_parsed.symbols
                if s.kind == "class" and s.qualname == target.parent_class
            ]
            if not owner_matches:
                return ([], [], [])
            owner_cls = owner_matches[0]

        # Build class -> direct resolved base classes map across project
        all_classes: list[ClassInfo] = []
        for pf in ctx.cache.files.values():
            all_classes.extend(pf.classes)

        class_by_key: dict[SymbolKey, ClassInfo] = {ci.symbol.key: ci for ci in all_classes}
        children_map: dict[SymbolKey, list[ClassInfo]] = {}
        parents_map: dict[SymbolKey, list[SymbolDef]] = {}

        for ci in all_classes:
            pf = ctx.cache.get_file(ci.symbol.file)
            if pf is None or not ci.bases:
                continue
            resolved_bases: list[SymbolDef] = []
            for bref in ci.bases:
                base_syms = self._resolve_base_class(ctx, pf, bref)
                for bsym in base_syms:
                    if bsym.kind == "class" and bsym.key != ci.symbol.key:
                        resolved_bases.append(bsym)
                        children_map.setdefault(bsym.key, []).append(ci)
            parents_map[ci.symbol.key] = resolved_bases

        # BFS downward from owner_cls for subclasses
        subclasses: list[tuple[ClassInfo, int]] = []
        visited: set[SymbolKey] = {owner_cls.key}
        q: deque[tuple[SymbolKey, int]] = deque([(owner_cls.key, 0)])
        while q:
            ckey, dist = q.popleft()
            for child_ci in children_map.get(ckey, ()):
                if child_ci.symbol.key in visited:
                    continue
                visited.add(child_ci.symbol.key)
                subclasses.append((child_ci, dist + 1))
                q.append((child_ci.symbol.key, dist + 1))

        overrides: list[OverrideHit] = []
        subclass_syms: list[SymbolDef] = [ci.symbol for ci, _ in subclasses]
        base_method_syms: list[SymbolDef] = []

        if target.kind == "class":
            for ci, dist in subclasses:
                overrides.append(
                    OverrideHit(
                        rel_path=ci.symbol.rel_path,
                        line=ci.symbol.line,
                        name=ci.symbol.qualname,
                        kind="subclass",
                        distance=dist,
                        symbol=ci.symbol,
                    )
                )
        else:
            # Find methods in subclasses overriding target.name
            for ci, dist in subclasses:
                sub_pf = ctx.cache.get_file(ci.symbol.file)
                if sub_pf is None:
                    continue
                expected_qn = f"{ci.symbol.qualname}.{target.name}"
                for s in sub_pf.symbols:
                    if s.kind == "method" and s.qualname == expected_qn:
                        overrides.append(
                            OverrideHit(
                                rel_path=s.rel_path,
                                line=s.line,
                                name=s.qualname,
                                kind="override",
                                distance=dist,
                                symbol=s,
                            )
                        )

            # Walk upward from owner_cls to find ancestor methods that target overrides
            up_visited: set[SymbolKey] = {owner_cls.key}
            up_q: deque[SymbolKey] = deque([owner_cls.key])
            while up_q:
                ckey = up_q.popleft()
                for bsym in parents_map.get(ckey, ()):
                    if bsym.key in up_visited:
                        continue
                    up_visited.add(bsym.key)
                    up_q.append(bsym.key)
                    bpf = ctx.cache.get_file(bsym.file)
                    if bpf is None:
                        continue
                    expected_qn = f"{bsym.qualname}.{target.name}"
                    for s in bpf.symbols:
                        if s.kind == "method" and s.qualname == expected_qn:
                            base_method_syms.append(s)

        return (overrides, subclass_syms, base_method_syms)

    def _resolve_base_class(
        self,
        ctx: _ProjectContext,
        parsed: ParsedFile,
        bref: BaseRef,
    ) -> list[SymbolDef]:
        syms = self._resolve_jedi_goto_symbol(ctx, parsed, bref.line, bref.col)
        if syms:
            return [s for s in syms if s.kind == "class"]
        # Fallback: same-file class match
        tail = bref.expr.rsplit(".", 1)[-1]
        return [s for s in parsed.symbols if s.kind == "class" and s.name == tail]

    def _build_route_index(self, ctx: _ProjectContext) -> dict[str, object]:
        # Map (file, var_name) -> RouterDef
        router_defs: dict[tuple[Path, str], tuple[str, list[tuple[Path, int, int]]]] = {}
        for pf in ctx.cache.files.values():
            for rd in pf.routers:
                router_defs[(pf.path, rd.var_name)] = (
                    rd.prefix,
                    [(pf.path, ln, col) for ln, col, _ in rd.dep_refs],
                )

        # Resolve mounts: child (file, var) -> list of (parent (file, var), mount_prefix, dep_refs)
        child_mounts: dict[tuple[Path, str], list[tuple[tuple[Path, str], str, list[tuple[Path, int, int]]]]] = {}
        for pf in ctx.cache.files.values():
            for mc in pf.mounts:
                child_key = self._resolve_router_var(ctx, pf, mc.router_line, mc.router_col, mc.router_expr)
                parent_key = (pf.path, mc.parent_var.split(".", 1)[0])
                deps = [(pf.path, ln, col) for ln, col, _ in mc.dep_refs]
                child_mounts.setdefault(child_key, []).append((parent_key, mc.prefix, deps))

        def _prefixes_and_deps(
            owner_key: tuple[Path, str],
            seen: set[tuple[Path, str]] | None = None,
        ) -> list[tuple[str, list[tuple[Path, int, int]]]]:
            if seen is None:
                seen = set()
            if owner_key in seen:
                return [("", [])]
            seen = seen | {owner_key}
            own_prefix, own_deps = router_defs.get(owner_key, ("", []))
            mounts = child_mounts.get(owner_key)
            if not mounts:
                return [(own_prefix, list(own_deps))]
            results: list[tuple[str, list[tuple[Path, int, int]]]] = []
            for parent_key, mount_prefix, mount_deps in mounts:
                for p_pref, p_deps in _prefixes_and_deps(parent_key, seen):
                    combined = _normalize_path(p_pref, mount_prefix, own_prefix)
                    results.append((combined, p_deps + mount_deps + list(own_deps)))
            return results

        handler_to_routes: dict[SymbolKey, list[RouteHit]] = {}
        dep_to_routes: dict[SymbolKey, list[RouteHit]] = {}
        all_routes: list[RouteHit] = []

        for pf in ctx.cache.files.values():
            for ep in pf.routes:
                # Resolve owner router variable (local or imported)
                owner_key = (pf.path, ep.owner_var.split(".", 1)[0])
                if owner_key not in router_defs and owner_key not in child_mounts:
                    # Check if owner_var is imported from another file
                    for ia in pf.import_aliases:
                        if ia.as_name == ep.owner_var:
                            owner_key = self._resolve_router_var(ctx, pf, ia.line, ia.as_col, ep.owner_var)
                            break

                # Resolve handler symbol
                handler_sym: SymbolDef | None = None
                if ep.handler_qualname:
                    matches = pf.symbol_by_qualname(ep.handler_qualname)
                    if matches:
                        handler_sym = matches[0]
                elif ep.handler_ref is not None:
                    hsyms = self._resolve_jedi_goto_symbol(ctx, pf, ep.handler_ref[0], ep.handler_ref[1])
                    if hsyms:
                        handler_sym = hsyms[0]

                prefix_variants = _prefixes_and_deps(owner_key)
                ep_deps = [(pf.path, ln, col) for ln, col, _ in ep.dep_refs]

                for pref, inherited_deps in prefix_variants:
                    full_path = _normalize_path(pref, ep.path)
                    all_dep_locs = inherited_deps + ep_deps
                    dep_syms: list[SymbolDef] = []
                    for df, dln, dcol in all_dep_locs:
                        dpf = ctx.cache.get_file(df)
                        if dpf is not None:
                            dep_syms.extend(self._resolve_jedi_goto_symbol(ctx, dpf, dln, dcol))

                    for method in ep.methods:
                        rhit = RouteHit(
                            method=method,
                            path=full_path,
                            rel_path=ep.rel_path,
                            line=ep.line,
                            handler=handler_sym.qualname if handler_sym else (ep.handler_qualname or "<handler>"),
                        )
                        all_routes.append(rhit)
                        if handler_sym is not None:
                            handler_to_routes.setdefault(handler_sym.key, []).append(rhit)
                        for dsym in dep_syms:
                            dep_to_routes.setdefault(dsym.key, []).append(rhit)

        return {
            "handler_to_routes": handler_to_routes,
            "dep_to_routes": dep_to_routes,
            "all_routes": all_routes,
        }

    def _resolve_router_var(
        self,
        ctx: _ProjectContext,
        parsed: ParsedFile,
        line: int,
        col: int,
        expr: str,
    ) -> tuple[Path, str]:
        try:
            script = ctx.script(parsed)
            defs = script.goto(line=line, column=col, follow_imports=True)
            for d in defs:
                dpath = ctx.in_project(d.module_path)
                if dpath is not None and d.name:
                    return (dpath, d.name)
        except Exception:
            pass
        return (parsed.path, expr.rsplit(".", 1)[-1])

    def _trace_call_graph(
        self,
        ctx: _ProjectContext,
        target: SymbolDef,
        depth: int,
        subclass_syms: list[SymbolDef],
        handler_to_routes: dict[SymbolKey, list[RouteHit]],
    ) -> tuple[list[CallerHit], set[SymbolKey], set[tuple[str, int]], set[SymbolKey]]:
        """BFS upward from target: callers up to `depth`, reachability up to `_MAX_REACH_DEPTH`."""
        max_bfs_depth = max(depth, _MAX_REACH_DEPTH)
        visited_syms: set[SymbolKey] = {target.key}
        reached_keys: set[SymbolKey] = {target.key}
        confirmed_positions: set[tuple[str, int]] = {(target.rel_path, target.line)}
        direct_caller_keys: set[SymbolKey] = set()

        # Frontier entries: (symbol, current_depth, emit_callers)
        frontier: list[tuple[SymbolDef, int, bool]] = [(target, 0, True)]

        # If target is a Class, subclasses also reach target for route/test discovery
        if target.kind == "class":
            for sub in subclass_syms:
                reached_keys.add(sub.key)
                if sub.key not in visited_syms:
                    visited_syms.add(sub.key)
                    frontier.append((sub, 1, False))

        # Deduplicate callers by (rel_path, line, name) preserving smallest depth
        caller_map: dict[tuple[str, int, str], CallerHit] = {}

        for cur_depth in range(1, max_bfs_depth + 1):
            next_frontier: list[tuple[SymbolDef, int, bool]] = []
            for sym, _, emit_callers in frontier:
                refs = self._find_references_for_symbol(ctx, sym)
                for ref_pf, ref_line, _, is_imp in refs:
                    enclosing = ref_pf.enclosing_at(ref_line)

                    # Skip self-recursion and mutual-recursion back into target itself
                    if enclosing is not None and enclosing.key in (sym.key, target.key):
                        continue

                    # Skip subclass header reference when target is a Class (already reported under overrides!)
                    if (
                        sym.key == target.key
                        and target.kind == "class"
                        and enclosing is not None
                        and enclosing.kind == "class"
                        and enclosing.line == ref_line
                    ):
                        continue

                    confirmed_positions.add((ref_pf.rel_path, ref_line))

                    if enclosing is not None:
                        reached_keys.add(enclosing.key)
                        caller_name = enclosing.qualname
                        is_test = enclosing.is_test
                        is_route_handler = enclosing.key in handler_to_routes
                        enc_key: SymbolKey | None = enclosing.key
                    else:
                        caller_name = "<re-export>" if is_imp else "<module>"
                        is_test = False
                        is_route_handler = False
                        enc_key = None

                    if emit_callers and cur_depth <= depth:
                        if cur_depth == 1 and enc_key is not None:
                            direct_caller_keys.add(enc_key)
                        # Tests are reported cleanly in `tests:` section instead of duplicating in `callers:`
                        if not is_test:
                            ckey = (ref_pf.rel_path, ref_line, caller_name)
                            existing = caller_map.get(ckey)
                            if existing is None or cur_depth < existing.depth:
                                caller_map[ckey] = CallerHit(
                                    rel_path=ref_pf.rel_path,
                                    line=ref_line,
                                    name=caller_name,
                                    depth=cur_depth,
                                    is_test=False,
                                    is_route_handler=is_route_handler,
                                    enclosing_key=enc_key,
                                )

                    if enclosing is not None and enclosing.key not in visited_syms:
                        visited_syms.add(enclosing.key)
                        # Continue expanding callers if we're within depth OR reaching tests/routes
                        next_frontier.append((enclosing, cur_depth, emit_callers and not is_test))

            if not next_frontier:
                break
            frontier = next_frontier

        return (list(caller_map.values()), reached_keys, confirmed_positions, direct_caller_keys)

    def _collect_routes(
        self,
        reached_keys: set[SymbolKey],
        route_index: dict[str, object],
    ) -> list[RouteHit]:
        handler_to_routes: dict[SymbolKey, list[RouteHit]] = route_index["handler_to_routes"]  # type: ignore[assignment]
        dep_to_routes: dict[SymbolKey, list[RouteHit]] = route_index["dep_to_routes"]  # type: ignore[assignment]
        seen: set[tuple[str, str]] = set()
        out: list[RouteHit] = []
        for key in reached_keys:
            for rhit in (*handler_to_routes.get(key, ()), *dep_to_routes.get(key, ())):
                rk = (rhit.method, rhit.path)
                if rk not in seen:
                    seen.add(rk)
                    out.append(rhit)
        return out

    def _collect_tests(
        self,
        ctx: _ProjectContext,
        reached_keys: set[SymbolKey],
        routes: list[RouteHit],
    ) -> tuple[list[TestHit], list[UnsureHit]]:
        sym_by_key: dict[SymbolKey, SymbolDef] = {}
        all_tests: list[SymbolDef] = []
        all_fixtures: list[SymbolDef] = []
        any_test_client = False

        for pf in ctx.cache.files.values():
            if pf.has_test_client:
                any_test_client = True
            for s in pf.symbols:
                sym_by_key[s.key] = s
                if s.is_test and s.test_node_id:
                    all_tests.append(s)
                if s.is_fixture and s.fixture_name:
                    all_fixtures.append(s)

        test_hits: dict[str, TestHit] = {}
        unsure_hits: list[UnsureHit] = []

        # 1. Direct & transitive reaching tests from call graph
        for key in reached_keys:
            sym = sym_by_key.get(key)
            if sym is not None and sym.is_test and sym.test_node_id:
                test_hits[sym.test_node_id] = TestHit(
                    node_id=sym.test_node_id,
                    rel_path=sym.rel_path,
                    line=sym.line,
                )

        # 2. Tests reaching target via pytest fixtures (including fixture-to-fixture chains & conftest.py)
        reached_fixtures: deque[SymbolDef] = deque()
        seen_fixture_keys: set[SymbolKey] = set()
        for key in reached_keys:
            sym = sym_by_key.get(key)
            if sym is not None and sym.is_fixture and sym.fixture_name:
                reached_fixtures.append(sym)
                seen_fixture_keys.add(sym.key)

        def _fixture_in_scope(fix: SymbolDef, consumer: SymbolDef) -> bool:
            if fix.file == consumer.file:
                return True
            if fix.file.name == "conftest.py":
                try:
                    consumer.file.relative_to(fix.file.parent)
                    return True
                except ValueError:
                    return False
            return False

        while reached_fixtures:
            fx = reached_fixtures.popleft()
            fname = fx.fixture_name
            if not fname:
                continue
            # Fixture used by another fixture
            for other_fx in all_fixtures:
                if other_fx.key in seen_fixture_keys:
                    continue
                if fname in other_fx.param_names and _fixture_in_scope(fx, other_fx):
                    seen_fixture_keys.add(other_fx.key)
                    reached_fixtures.append(other_fx)
            # Fixture used by a test
            for t in all_tests:
                if t.test_node_id and (fname in t.param_names or fname in t.usefixtures):
                    if _fixture_in_scope(fx, t):
                        test_hits[t.test_node_id] = TestHit(
                            node_id=t.test_node_id,
                            rel_path=t.rel_path,
                            line=t.line,
                        )

        # 3. Tests invoking discovered FastAPI/Flask routes via TestClient / test_client
        if routes:
            compiled = [(r, _route_path_to_regex(r.path)) for r in routes]
            for pf in ctx.cache.files.values():
                for call in pf.test_http_calls:
                    for rhit, pat in compiled:
                        if call.method == rhit.method and pat.match(call.path):
                            if pf.has_test_client or any_test_client:
                                test_hits[call.test_node_id] = TestHit(
                                    node_id=call.test_node_id,
                                    rel_path=call.rel_path,
                                    line=call.line,
                                )
                            else:
                                unsure_hits.append(
                                    UnsureHit(
                                        rel_path=call.rel_path,
                                        line=call.line,
                                        reason=f"http {call.method} {call.path}",
                                    )
                                )
                            break

        return (list(test_hits.values()), unsure_hits)

    def _collect_unsure(
        self,
        ctx: _ProjectContext,
        target: SymbolDef,
        confirmed_positions: set[tuple[str, int]],
        base_method_syms: list[SymbolDef],
        extra_unsure: list[UnsureHit],
        callers: list[CallerHit],
        tests: list[TestHit],
        direct_caller_keys: set[SymbolKey],
    ) -> list[UnsureHit]:
        seen: set[tuple[str, int, str]] = set()
        dyn_lines: set[tuple[str, int]] = set()
        out: list[UnsureHit] = []
        existing_caller_keys = {(c.rel_path, c.line, c.name) for c in callers}
        existing_test_ids = {t.node_id for t in tests}

        def _add(rel_path: str, line: int, reason: str) -> None:
            key = (rel_path, line, reason)
            if key not in seen:
                seen.add(key)
                dyn_lines.add((rel_path, line))
                out.append(UnsureHit(rel_path=rel_path, line=line, reason=reason))

        for hit in extra_unsure:
            _add(hit.rel_path, hit.line, hit.reason)

        # 1. Dynamic reflection & string-dispatch references across project
        match_names = {target.name, target.qualname}
        for pf in ctx.cache.files.values():
            for dref in pf.dynamic_refs:
                if dref.target_name in match_names:
                    if (dref.rel_path, dref.line) in confirmed_positions:
                        continue
                    _add(dref.rel_path, dref.line, dref.reason)

        # 1b. Dotted string-literal paths (e.g. "core.compute_price" in task/import strings)
        mod_stem = target.file.stem
        dotted_targets = {f"{mod_stem}.{target.qualname}"}
        if target.qualname != target.name:
            dotted_targets.add(f"{mod_stem}.{target.name}")
        for pf in ctx.cache.files.values():
            for ln, lit in pf.dotted_string_refs:
                if (pf.rel_path, ln) in confirmed_positions or (pf.rel_path, ln) in dyn_lines:
                    continue
                if any(lit == dt or lit.endswith("." + dt) for dt in dotted_targets):
                    _add(pf.rel_path, ln, "text-only match")

        # 2. Unresolved attribute calls (`x.<target.name>(...)`) where Jedi cannot resolve receiver type
        #    If Jedi resolves to a DIFFERENT symbol (e.g. same-named function/method), skip cleanly!
        for pf in ctx.cache.files.values():
            if pf.syntax_error:
                continue
            matching_attrs = [ac for ac in pf.attr_calls if ac.attr == target.name]
            if not matching_attrs:
                continue
            script = ctx.script(pf)
            for ac in matching_attrs:
                if (pf.rel_path, ac.line) in confirmed_positions:
                    continue
                if pf.path == target.file and target.def_line <= ac.line <= target.end_line:
                    continue
                try:
                    defs = script.goto(line=ac.line, column=ac.col, follow_imports=True)
                    if not defs:
                        defs = script.infer(line=ac.line, column=ac.col)
                except Exception:
                    defs = []

                if not defs:
                    _add(pf.rel_path, ac.line, f"unresolved .{target.name}")
                else:
                    # Check if Jedi actually resolved this right to our target (missed by get_references)
                    hit_target = any(
                        ctx.in_project(d.module_path) == target.file and d.line == target.line
                        for d in defs
                    )
                    if hit_target:
                        confirmed_positions.add((pf.rel_path, ac.line))
                        enc = pf.enclosing_at(ac.line)
                        if enc is not None and enc.is_test and enc.test_node_id:
                            if enc.test_node_id not in existing_test_ids:
                                existing_test_ids.add(enc.test_node_id)
                                tests.append(TestHit(node_id=enc.test_node_id, rel_path=enc.rel_path, line=enc.line))
                        else:
                            cname = enc.qualname if enc else "<module>"
                            ckey = (pf.rel_path, ac.line, cname)
                            if ckey not in existing_caller_keys:
                                existing_caller_keys.add(ckey)
                                callers.append(
                                    CallerHit(
                                        rel_path=pf.rel_path,
                                        line=ac.line,
                                        name=cname,
                                        depth=1,
                                        is_test=False,
                                        enclosing_key=enc.key if enc else None,
                                    )
                                )

        # 3. Polymorphic dispatch: if target overrides Base.method, calls to Base.method may hit target
        for bsym in base_method_syms:
            base_refs = self._find_references_for_symbol(ctx, bsym)
            for ref_pf, ref_line, _, is_imp in base_refs:
                if is_imp:
                    continue
                if (ref_pf.rel_path, ref_line) in confirmed_positions:
                    continue
                enc = ref_pf.enclosing_at(ref_line)
                if enc is not None and (enc.key == target.key or enc.key in direct_caller_keys):
                    continue
                _add(ref_pf.rel_path, ref_line, f"polymorphic via {bsym.qualname}")

        return out
