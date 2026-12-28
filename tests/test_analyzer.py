# tests/test_analyzer.py
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from blast_radius import BlastRadiusAnalyzer, BlastRadiusResult, estimate_tokens, format_result

SAMPLE_ROOT = Path(__file__).parent / "sample_project"


@pytest.fixture
def analyzer() -> BlastRadiusAnalyzer:
    return BlastRadiusAnalyzer(root=SAMPLE_ROOT)


def test_aliased_import_routes_tests_dynamic_and_same_named(analyzer: BlastRadiusAnalyzer) -> None:
    res = analyzer.analyze("core.py", "compute_price", depth=1)
    assert isinstance(res, BlastRadiusResult)

    # Aliased import (`from core import compute_price as calc_price`) -> quote_order
    caller_names = {(c.rel_path, c.name, c.depth) for c in res.callers}
    assert ("service.py", "quote_order", 1) in caller_names
    assert ("flask_app.py", "legacy_quote", 1) in caller_names

    # Same-named function in legacy.py must NOT leak into callers or unsure
    assert all(c.rel_path != "legacy.py" for c in res.callers)
    assert all(u.rel_path != "legacy.py" for u in res.unsure)

    # Both FastAPI (prefix + router prefix) and Flask routes discovered
    route_pairs = {(r.method, r.path) for r in res.routes}
    assert ("GET", "/api/v1/price") in route_pairs
    assert ("POST", "/legacy-quote") in route_pairs

    # Direct test, transitive test, and TestClient HTTP route test all found
    test_ids = {t.node_id for t in res.tests}
    assert "tests/test_sample.py::test_compute_price_direct" in test_ids
    assert "tests/test_sample.py::test_quote_order" in test_ids
    assert "tests/test_sample.py::test_price_route_http" in test_ids

    # Dynamic getattr call placed strictly under unsure (never callers)
    assert all(c.rel_path != "dynamic.py" for c in res.callers)
    assert any(u.rel_path == "dynamic.py" and "getattr" in u.reason for u in res.unsure)

    # High risk due to reaching routes
    assert res.risk == "high"


def test_indirect_callers_depth_1_2_3(analyzer: BlastRadiusAnalyzer) -> None:
    d1 = analyzer.analyze("core.py", "compute_price", depth=1)
    d2 = analyzer.analyze("core.py", "compute_price", depth=2)
    d3 = analyzer.analyze("core.py", "compute_price", depth=3)
    assert isinstance(d1, BlastRadiusResult)
    assert isinstance(d2, BlastRadiusResult)
    assert isinstance(d3, BlastRadiusResult)

    names_d1 = {c.name for c in d1.callers}
    names_d2 = {c.name for c in d2.callers}
    names_d3 = {c.name for c in d3.callers}

    assert "quote_order" in names_d1
    assert "checkout" not in names_d1
    assert "get_price" not in names_d1

    assert "checkout" in names_d2
    assert "get_price" in names_d2
    assert "batch_checkout" not in names_d2

    assert "batch_checkout" in names_d3


def test_fastapi_depends_route_reachability(analyzer: BlastRadiusAnalyzer) -> None:
    res = analyzer.analyze("core.py", "verify_token", depth=1)
    assert isinstance(res, BlastRadiusResult)
    assert ("GET", "/api/v1/price") in {(r.method, r.path) for r in res.routes}
    assert res.risk == "high"


def test_same_named_function_isolated(analyzer: BlastRadiusAnalyzer) -> None:
    res = analyzer.analyze("legacy.py", "compute_price", depth=2)
    assert isinstance(res, BlastRadiusResult)
    caller_pairs = {(c.rel_path, c.name) for c in res.callers}
    assert ("legacy.py", "run_legacy_billing") in caller_pairs
    # Must NOT pick up core.py's callers or routes
    assert all(c.rel_path == "legacy.py" for c in res.callers)
    assert res.routes == []


def test_inheritance_subclasses_overrides_and_unresolved_attr(analyzer: BlastRadiusAnalyzer) -> None:
    # Class target: finds direct and transitive subclasses + fixture-mediated test
    cls_res = analyzer.analyze("pricing.py", "BasePricer", depth=1)
    assert isinstance(cls_res, BlastRadiusResult)
    override_names = {o.name for o in cls_res.overrides}
    assert {"StandardPricer", "VipPricer", "EnterprisePricer"} <= override_names
    assert "tests/test_sample.py::test_pricer_fixture" in {t.node_id for t in cls_res.tests}

    # Method target: finds overrides, super().discount caller, inherited StandardPricer().discount caller,
    # and dynamic untyped `pricer.discount(amount)` under unsure!
    m_res = analyzer.analyze("pricing.py", "BasePricer.discount", depth=1)
    assert isinstance(m_res, BlastRadiusResult)
    m_overrides = {o.name for o in m_res.overrides}
    assert {"VipPricer.discount", "EnterprisePricer.discount"} <= m_overrides
    caller_names = {c.name for c in m_res.callers}
    assert "VipPricer.discount" in caller_names  # super().discount
    assert "apply_standard" in caller_names      # inherited StandardPricer().discount
    assert any(u.rel_path == "dynamic.py" and "unresolved .discount" in u.reason for u in m_res.unsure)


def test_direct_and_mutual_recursion_terminates_cleanly(analyzer: BlastRadiusAnalyzer) -> None:
    # Direct self-recursion
    fact = analyzer.analyze("recursion.py", "factorial", depth=3)
    assert isinstance(fact, BlastRadiusResult)
    assert [c.name for c in fact.callers] == ["run_factorial"]

    # Mutual recursion: is_even <-> is_odd <- parity_check
    even = analyzer.analyze("recursion.py", "is_even", depth=3)
    assert isinstance(even, BlastRadiusResult)
    by_name = {c.name: c.depth for c in even.callers}
    assert by_name["is_odd"] == 1
    assert by_name["parity_check"] == 2
    assert "is_even" not in by_name


def test_never_claims_safe_when_nothing_found(analyzer: BlastRadiusAnalyzer) -> None:
    text = analyzer.analyze_text("core.py", "unused_helper", depth=1)
    assert text.startswith("risk: low (")
    assert "safe" not in text.lower()
    # Empty sections must be omitted
    for section in ("callers:", "overrides:", "tests:", "routes:", "unsure:"):
        assert section not in text


def test_bad_file_ambiguous_symbol_and_bad_depth_errors(analyzer: BlastRadiusAnalyzer) -> None:
    # Bad file -> single-line error with close file choices
    err_file = analyzer.analyze_text("cor.py", "compute_price")
    assert "\n" not in err_file
    assert err_file.startswith("error:")
    assert "core.py" in err_file

    # Ambiguous unqualified method matching Alpha.run and Beta.run
    err_ambig = analyzer.analyze_text("ambiguous.py", "run")
    assert "\n" not in err_ambig
    assert "ambiguous" in err_ambig.lower()
    assert "Alpha.run" in err_ambig and "Beta.run" in err_ambig

    # Unknown symbol -> lists available choices
    err_missing = analyzer.analyze_text("core.py", "does_not_exist")
    assert "\n" not in err_missing
    assert "compute_price" in err_missing

    # Invalid depth
    err_depth = analyzer.analyze_text("core.py", "compute_price", depth=5)
    assert "\n" not in err_depth
    assert "depth" in err_depth.lower()


def test_skips_ignored_directories(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text("def needle():\n    return 1\n", encoding="utf-8")
    (tmp_path / "real.py").write_text("from target import needle\ndef ok():\n    return needle()\n", encoding="utf-8")
    for ignored in (".git", "venv", ".venv", "node_modules", "build", "dist"):
        d = tmp_path / ignored
        d.mkdir(parents=True)
        (d / "noise.py").write_text(
            "from target import needle\ndef ghost():\n    return needle()\ngetattr(object, 'needle')\n",
            encoding="utf-8",
        )

    az = BlastRadiusAnalyzer(root=tmp_path)
    res = az.analyze("target.py", "needle", depth=2)
    assert isinstance(res, BlastRadiusResult)
    assert [(c.rel_path, c.name) for c in res.callers] == [("real.py", "ok")]
    assert res.unsure == []


def test_incremental_cache_reparses_only_changed_file(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "user_a.py").write_text("from mod import alpha\ndef fa():\n    return alpha()\n", encoding="utf-8")
    (tmp_path / "user_b.py").write_text("def fb():\n    return 2\n", encoding="utf-8")

    az = BlastRadiusAnalyzer(root=tmp_path)
    ctx = az.get_context(tmp_path)

    res1 = az.analyze("mod.py", "alpha", depth=1)
    assert isinstance(res1, BlastRadiusResult)
    assert {c.name for c in res1.callers} == {"fa"}
    initial_parses = ctx.cache.stats.parse_count
    assert initial_parses == 3

    # Second run with no changes -> 0 files re-parsed!
    az.analyze("mod.py", "alpha", depth=1)
    assert ctx.cache.stats.parse_count == initial_parses
    assert ctx.cache.stats.last_parsed_files == []

    # Modify ONLY user_b.py to call alpha() -> only user_b.py re-parsed!
    time.sleep(0.02)
    user_b = tmp_path / "user_b.py"
    user_b.write_text("from mod import alpha\ndef fb():\n    return alpha()\n", encoding="utf-8")
    # Bump mtime explicitly for coarse filesystems
    st = user_b.stat()
    os.utime(user_b, ns=(st.st_atime_ns + 1_000_000_000, st.st_mtime_ns + 1_000_000_000))

    res2 = az.analyze("mod.py", "alpha", depth=1)
    assert isinstance(res2, BlastRadiusResult)
    assert ctx.cache.stats.parse_count == initial_parses + 1
    assert ctx.cache.stats.last_parsed_files == ["user_b.py"]
    assert {c.name for c in res2.callers} == {"fa", "fb"}


def test_output_hard_token_limit_and_truncation(tmp_path: Path) -> None:
    (tmp_path / "hub.py").write_text("def shared():\n    return 1\n", encoding="utf-8")
    lines = ["from hub import shared\n"]
    for i in range(45):
        lines.append(f"def consumer_function_number_{i}():\n    return shared()\n")
    (tmp_path / "many.py").write_text("\n".join(lines), encoding="utf-8")

    az = BlastRadiusAnalyzer(root=tmp_path)
    text = az.analyze_text("hub.py", "shared", depth=1, max_tokens=300)
    assert estimate_tokens(text) <= 300
    assert "+ " not in text
    assert "more" in text and "+" in text
    # No source code leaked
    assert "return shared()" not in text
    assert "def shared" not in text


def test_never_executes_target_project_code(tmp_path: Path) -> None:
    marker = tmp_path / "pwned.txt"
    (tmp_path / "evil.py").write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('ran')\n"
        "raise RuntimeError('should never execute')\n\n"
        "def target_fn():\n    return 1\n",
        encoding="utf-8",
    )
    (tmp_path / "caller.py").write_text(
        "from evil import target_fn\ndef use_it():\n    return target_fn()\n",
        encoding="utf-8",
    )

    az = BlastRadiusAnalyzer(root=tmp_path)
    res = az.analyze("evil.py", "target_fn", depth=1)
    assert isinstance(res, BlastRadiusResult)
    assert not marker.exists()
    assert [c.name for c in res.callers] == ["use_it"]


def test_dynamic_globals_text_only_and_duplicate_symbol_disambiguation(tmp_path: Path) -> None:
    (tmp_path / "tasks.py").write_text(
        "if True:\n    def job():\n        return 1\nelse:\n    def job():\n        return 2\n\n"
        "def run_tax():\n    return 5\n",
        encoding="utf-8",
    )
    (tmp_path / "runner.py").write_text(
        'TASK_NAME = "tasks.run_tax"\n'
        'def kick():\n    return globals()["run_tax"]()\n',
        encoding="utf-8",
    )

    az = BlastRadiusAnalyzer(root=tmp_path)

    # Duplicate definition in same file -> ambiguous one-line error with @line choices
    err = az.analyze_text("tasks.py", "job")
    assert "\n" not in err
    assert "job@2" in err and "job@5" in err

    # Selecting disambiguated choice works
    ok = az.analyze("tasks.py", "job@2")
    assert isinstance(ok, BlastRadiusResult)

    # Dynamic globals() and dotted text-only match appear under unsure
    res = az.analyze("tasks.py", "run_tax")
    assert isinstance(res, BlastRadiusResult)
    reasons = {u.reason for u in res.unsure}
    assert "dynamic globals" in reasons
    assert "text-only match" in reasons


def test_override_method_flags_base_polymorphic_dispatch_as_unsure(analyzer: BlastRadiusAnalyzer) -> None:
    res = analyzer.analyze("pricing.py", "VipPricer.discount", depth=1)
    assert isinstance(res, BlastRadiusResult)
    assert any(o.name == "EnterprisePricer.discount" for o in res.overrides)
    assert any("polymorphic via BasePricer.discount" in u.reason for u in res.unsure)
