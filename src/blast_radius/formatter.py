# src/blast_radius/formatter.py
from __future__ import annotations

import re
from typing import Sequence

from blast_radius.models import (
    BlastRadiusResult,
    CallerHit,
    OverrideHit,
    RiskLevel,
    RouteHit,
    TestHit,
    UnsureHit,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def estimate_tokens(text: str) -> int:
    """Conservative token count estimator (matches or slightly exceeds BPE tokens)."""
    if not text:
        return 0
    return max(len(_TOKEN_RE.findall(text)), (len(text) + 3) // 4)


def score_risk(
    callers: Sequence[CallerHit],
    overrides: Sequence[OverrideHit],
    tests: Sequence[TestHit],
    routes: Sequence[RouteHit],
    unsure: Sequence[UnsureHit],
) -> tuple[RiskLevel, str]:
    """Compute risk level and one concise reason. Never claims a change is safe."""
    non_test_callers = [c for c in callers if not c.is_test]
    caller_files = {c.rel_path for c in non_test_callers}

    if routes:
        r_label = "route" if len(routes) == 1 else "routes"
        extra = f", {len(non_test_callers)} callers" if non_test_callers else ""
        return ("high", f"{len(routes)} {r_label} reach symbol{extra}")

    if len(non_test_callers) >= 5 and len(caller_files) >= 2:
        return ("high", f"{len(non_test_callers)} callers across {len(caller_files)} files")

    if len(non_test_callers) + len(overrides) >= 8:
        return ("high", f"{len(non_test_callers)} callers and {len(overrides)} overrides")

    if overrides and non_test_callers:
        o_label = "override" if len(overrides) == 1 else "overrides"
        c_label = "caller" if len(non_test_callers) == 1 else "callers"
        return ("medium", f"{len(non_test_callers)} {c_label}, {len(overrides)} {o_label}")

    if overrides:
        o_label = "subclass/override" if len(overrides) == 1 else "subclasses/overrides"
        return ("medium", f"{len(overrides)} {o_label}")

    if non_test_callers:
        c_label = "caller" if len(non_test_callers) == 1 else "callers"
        suffix = f", {len(unsure)} unsure" if unsure else ""
        return ("medium", f"{len(non_test_callers)} static {c_label}{suffix}")

    if unsure:
        u_label = "ref" if len(unsure) == 1 else "refs"
        return ("medium", f"{len(unsure)} dynamic/unresolved {u_label}")

    if tests:
        t_label = "test" if len(tests) == 1 else "tests"
        return ("low", f"{len(tests)} {t_label} only; dynamic/external callers unverified")

    return ("low", "no static refs found; dynamic/external callers unverified")


def _format_caller(hit: CallerHit) -> str:
    base = f"{hit.rel_path}:{hit.line} {hit.name}"
    if hit.depth > 1:
        return f"{base} (d{hit.depth})"
    return base


def _format_override(hit: OverrideHit) -> str:
    return f"{hit.rel_path}:{hit.line} {hit.name}"


def _format_test(hit: TestHit) -> str:
    return hit.node_id


def _format_route(hit: RouteHit) -> str:
    return f"{hit.method} {hit.path}"


def _format_unsure(hit: UnsureHit) -> str:
    return f"{hit.rel_path}:{hit.line} ({hit.reason})"


def _render_section(label: str, items: Sequence[str], omitted: int = 0) -> str:
    body = ", ".join(items)
    if omitted > 0:
        body = f"{body}, +{omitted} more" if body else f"+{omitted} more"
    return f"{label}: {body}"


def format_result(result: BlastRadiusResult, max_tokens: int = 300) -> str:
    """Format BlastRadiusResult into compact text strictly within max_tokens.

    Sections are ordered most-important-first, empty sections are omitted,
    and any truncation ends with '+N more'.
    """
    risk_line = f"risk: {result.risk} ({result.risk_reason})"

    # Priority order: most impactful first
    sections: list[tuple[str, list[str]]] = []
    if result.routes:
        sections.append(("routes", [_format_route(r) for r in result.routes]))
    if result.overrides:
        sections.append(("overrides", [_format_override(o) for o in result.overrides]))
    if result.callers:
        sections.append(("callers", [_format_caller(c) for c in result.callers]))
    if result.tests:
        sections.append(("tests", [_format_test(t) for t in result.tests]))
    if result.unsure:
        sections.append(("unsure", [_format_unsure(u) for u in result.unsure]))

    if not sections:
        return risk_line

    # Fast path: everything fits under budget
    full_lines = [risk_line, *(_render_section(lbl, items) for lbl, items in sections)]
    full_text = "\n".join(full_lines)
    if estimate_tokens(full_text) <= max_tokens:
        return full_text

    # Budget-aware selection: guarantee top item of each non-empty section (in priority order)
    # before expanding sections with remaining budget.
    kept_counts = [0] * len(sections)

    def _build_lines(counts: list[int]) -> list[str]:
        out = [risk_line]
        dropped_total = 0
        for (lbl, items), cnt in zip(sections, counts):
            if cnt > 0:
                rem = len(items) - cnt
                out.append(_render_section(lbl, items[:cnt], omitted=rem))
            else:
                dropped_total += len(items)
        if dropped_total > 0:
            out.append(f"+{dropped_total} more")
        return out

    def _fits(counts: list[int]) -> bool:
        return estimate_tokens("\n".join(_build_lines(counts))) <= max_tokens

    # Pass 1: include at least 1 item per section in priority order
    for idx in range(len(sections)):
        trial = list(kept_counts)
        trial[idx] = 1
        if _fits(trial):
            kept_counts = trial

    # Pass 2: greedily add items round-robin weighted by priority (higher priority gets filled first
    # up to a soft cap of 4, then remaining budget fills priority order)
    soft_cap = 4
    for idx, (_, items) in enumerate(sections):
        while kept_counts[idx] < min(len(items), soft_cap):
            trial = list(kept_counts)
            trial[idx] += 1
            if _fits(trial):
                kept_counts = trial
            else:
                break

    # Pass 3: fill any leftover tokens in priority order
    for idx, (_, items) in enumerate(sections):
        while kept_counts[idx] < len(items):
            trial = list(kept_counts)
            trial[idx] += 1
            if _fits(trial):
                kept_counts = trial
            else:
                break

    return "\n".join(_build_lines(kept_counts))
