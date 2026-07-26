"""Static and pure-helper contracts for the Streamlit turbofan boundary."""

import ast
from pathlib import Path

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
    assert _session_signature(
        TurbofanInputs(overall_pressure_ratio=31.0), "hychem-a2-nox"
    ) != original


def test_expensive_result_signatures_include_local_settings() -> None:
    inputs = TurbofanInputs()
    finite = _finite_rate_signature(inputs, "hychem-a2-nox", 0.8, 2.0)
    assert _finite_rate_signature(inputs, "hychem-a2-nox", 0.9, 2.0) != finite
    assert _finite_rate_signature(inputs, "hychem-a2-nox", 0.8, 3.0) != finite
    mapped = _map_signature(inputs, "hychem-a2-nox", "bpr_fpr", 31)
    assert _map_signature(inputs, "hychem-a2-nox", "opr_tit", 31) != mapped
    assert _map_signature(inputs, "hychem-a2-nox", "bpr_fpr", 41) != mapped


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
        dpi = next(keyword for keyword in call.keywords if keyword.arg == "dpi")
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
