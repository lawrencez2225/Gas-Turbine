"""Static and pure-helper contracts for the Streamlit turbofan boundary."""

import ast
from pathlib import Path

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
