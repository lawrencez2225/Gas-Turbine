"""Static and pure-helper contracts for the Streamlit turbofan boundary."""

import ast
from pathlib import Path

import pytest

import gas_turbine_cycle.turbofan_dashboard as dashboard
from gas_turbine_cycle.turbofan_dashboard import (
    _finite_rate_signature,
    _map_signature,
    _session_signature,
)
from gas_turbine_cycle.turbofan_models import TurbofanInputs

DASHBOARD_PATH = Path("src/gas_turbine_cycle/turbofan_dashboard.py")


def test_session_signature_changes_with_inputs_or_mechanism() -> None:
    base = TurbofanInputs()
    original = _session_signature(base, "hychem-a2-nox")
    assert _session_signature(base, "ndodecane-reitz") != original
    assert (
        _session_signature(
            TurbofanInputs(overall_pressure_ratio=31.0), "hychem-a2-nox"
        )
        != original
    )


def test_expensive_result_signatures_include_local_settings() -> None:
    inputs = TurbofanInputs()
    finite = _finite_rate_signature(inputs, "hychem-a2-nox", 0.8, 2.0)
    assert _finite_rate_signature(inputs, "hychem-a2-nox", 0.9, 2.0) != finite
    assert _finite_rate_signature(inputs, "hychem-a2-nox", 0.8, 3.0) != finite
    mapped = _map_signature(inputs, "hychem-a2-nox", "bpr_fpr", 31)
    assert _map_signature(inputs, "hychem-a2-nox", "opr_tit", 31) != mapped
    assert _map_signature(inputs, "hychem-a2-nox", "bpr_fpr", 41) != mapped


def test_publication_signature_tracks_selection_and_relevant_map_result() -> (
    None
):
    inputs = TurbofanInputs()
    base = dashboard._publication_signature(
        inputs, "hychem-a2-nox", "turbofan_stations", "net_thrust_kn", None
    )
    assert (
        dashboard._publication_signature(
            inputs,
            "ndodecane-reitz",
            "turbofan_stations",
            "net_thrust_kn",
            None,
        )
        != base
    )
    assert (
        dashboard._publication_signature(
            inputs, "hychem-a2-nox", "turbofan_thrust", "net_thrust_kn", None
        )
        != base
    )
    map_result = object()
    mapped = dashboard._publication_signature(
        inputs, "hychem-a2-nox", "turbofan_map", "net_thrust_kn", map_result
    )
    assert (
        dashboard._publication_signature(
            inputs,
            "hychem-a2-nox",
            "turbofan_map",
            "tsfc_kg_per_kn_h",
            map_result,
        )
        != mapped
    )
    assert (
        dashboard._publication_signature(
            inputs, "hychem-a2-nox", "turbofan_map", "net_thrust_kn", object()
        )
        != mapped
    )


def test_ordinary_publication_rerun_neither_builds_nor_serializes(
    monkeypatch,
) -> None:
    state = {
        "tf_publication_signature": ("stale",),
        "tf_publication_files": {"png": b"stale"},
    }
    factory_calls: list[None] = []
    serialization_calls: list[object] = []
    monkeypatch.setattr(dashboard.st, "session_state", state)
    monkeypatch.setattr(
        dashboard,
        "figure_bytes",
        lambda *args, **kwargs: serialization_calls.append((args, kwargs)),
    )

    prepared = dashboard._prepare_publication_workspace(
        requested=False,
        signature=("current",),
        factory=lambda: factory_calls.append(None),
        stem="turbofan_stations",
    )

    assert prepared is None
    assert factory_calls == []
    assert serialization_calls == []
    assert "tf_publication_signature" not in state
    assert "tf_publication_files" not in state


def test_prepare_publication_serializes_all_formats_and_closes_figure(
    monkeypatch,
) -> None:
    state: dict[str, object] = {}
    figure = object()
    closed: list[object] = []
    calls: list[tuple[object, str, int]] = []
    monkeypatch.setattr(dashboard.st, "session_state", state)
    monkeypatch.setattr(dashboard.plt, "close", closed.append)
    monkeypatch.setattr(
        dashboard,
        "figure_bytes",
        lambda value, fmt, *, dpi: calls.append((value, fmt, dpi))
        or fmt.encode(),
    )

    prepared = dashboard._prepare_publication_workspace(
        requested=True,
        signature=("current",),
        factory=lambda: figure,
        stem="turbofan_stations",
    )
    assert calls == [(figure, fmt, 600) for fmt in ("png", "svg", "pdf")]
    assert closed == [figure]
    assert prepared == {
        "stem": "turbofan_stations",
        "png": b"png",
        "svg": b"svg",
        "pdf": b"pdf",
    }
    assert state["tf_publication_signature"] == ("current",)
    assert state["tf_publication_files"] == prepared


def test_prepare_publication_closes_figure_and_stores_no_bytes_on_failure(
    monkeypatch,
) -> None:
    state: dict[str, object] = {}
    figure = object()
    closed: list[object] = []
    monkeypatch.setattr(dashboard.st, "session_state", state)
    monkeypatch.setattr(dashboard.plt, "close", closed.append)

    def fail_on_svg(_figure, fmt, *, dpi):
        assert dpi == 600
        if fmt == "svg":
            raise RuntimeError("forced serialization failure")
        return fmt.encode()

    monkeypatch.setattr(dashboard, "figure_bytes", fail_on_svg)
    with pytest.raises(RuntimeError, match="forced serialization failure"):
        dashboard._prepare_publication_workspace(
            requested=True,
            signature=("current",),
            factory=lambda: figure,
            stem="turbofan_stations",
        )
    assert closed == [figure]
    assert state == {}


def test_combustion_disclosure_renders_complete_selected_metadata(
    monkeypatch,
) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(dashboard.st, "markdown", rendered.append)
    monkeypatch.setattr(dashboard.st, "caption", rendered.append)
    monkeypatch.setattr(dashboard.st, "warning", rendered.append)

    dashboard._render_combustion_provenance("hychem-a2-nox")

    visible = "\n".join(rendered)
    for text in (
        "Stanford HyChem A2 / POSF10325",
        "HyChem v2 plus Glarborg NOx chemistry",
        "71",
        "538",
        "no NTC low-temperature chemistry",
        "C. Saggese et al.",
        "homogeneous-reactor, mechanism-level trend",
        "not certification emissions",
        "spray/atomization",
        "droplet evaporation",
        "spatial mixing",
        "combustor/flame-tube flow field",
        "wall heat transfer",
    ):
        assert text in visible


def test_dashboard_discloses_ui_flow_limit_and_fixed_fuel_temperature(
    monkeypatch,
) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(dashboard.st, "caption", rendered.append)

    dashboard._render_dashboard_assumptions(
        TurbofanInputs(fuel_temperature_k=315.0)
    )

    visible = "\n".join(rendered)
    assert "5-200 kg/s" in visible
    assert "315 K" in visible
    assert "TurbofanInputs fixed/default assumption" in visible
    assert "no fuel-temperature widget" in visible


def test_finite_rate_workspace_failure_clears_stale_state_and_reports_error(
    monkeypatch,
) -> None:
    signature = _finite_rate_signature(
        TurbofanInputs(), "hychem-a2-nox", 0.8, 2.0
    )
    stale_result = object()
    session_state = {
        "tf_finite_rate_result": stale_result,
        "tf_finite_rate_signature": signature,
    }
    error_messages: list[str] = []

    def failing_solver(*_args, **_kwargs):
        raise RuntimeError("forced chemistry failure")

    monkeypatch.setattr(dashboard.st, "session_state", session_state)
    monkeypatch.setattr(dashboard.st, "error", error_messages.append)
    monkeypatch.setattr(dashboard, "solve_finite_rate", failing_solver)

    outcome = dashboard._run_finite_rate_workspace(
        equilibrium=object(),
        inlet_air=object(),
        local_equivalence_ratio=0.8,
        residence_times_s=(1.0e-4, 2.0e-3),
        signature=signature,
    )

    assert outcome is None
    assert "tf_finite_rate_result" not in session_state
    assert "tf_finite_rate_signature" not in session_state
    assert len(error_messages) == 1
    assert "有限速率化学求解失败" in error_messages[0]
    assert "发动机设计点结果仍可继续使用" in error_messages[0]


def test_finite_rate_workspace_success_records_result_and_signature(
    monkeypatch,
) -> None:
    signature = _finite_rate_signature(
        TurbofanInputs(), "hychem-a2-nox", 0.8, 2.0
    )
    expected_result = object()
    session_state: dict[str, object] = {}
    error_messages: list[str] = []

    monkeypatch.setattr(dashboard.st, "session_state", session_state)
    monkeypatch.setattr(dashboard.st, "error", error_messages.append)
    monkeypatch.setattr(
        dashboard,
        "solve_finite_rate",
        lambda *_args, **_kwargs: expected_result,
    )

    outcome = dashboard._run_finite_rate_workspace(
        equilibrium=object(),
        inlet_air=object(),
        local_equivalence_ratio=0.8,
        residence_times_s=(1.0e-4, 2.0e-3),
        signature=signature,
    )

    assert outcome is expected_result
    assert session_state["tf_finite_rate_result"] is expected_result
    assert session_state["tf_finite_rate_signature"] == signature
    assert error_messages == []


def test_every_figure_bytes_call_sets_600_dpi() -> None:
    tree = ast.parse(DASHBOARD_PATH.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "figure_bytes"
    ]
    assert calls
    for call in calls:
        dpi = next(
            keyword for keyword in call.keywords if keyword.arg == "dpi"
        )
        assert isinstance(dpi.value, ast.Constant)
        assert dpi.value.value == 600


def test_expensive_solver_calls_are_not_at_module_scope() -> None:
    tree = ast.parse(DASHBOARD_PATH.read_text(encoding="utf-8"))
    forbidden = {
        "solve_turbofan",
        "solve_finite_rate",
        "bpr_fpr_map",
        "opr_tit_map",
        "altitude_mach_map",
    }
    for statement in tree.body:
        assert not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in forbidden
            for node in ast.walk(statement)
        ) or isinstance(
            statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        )
