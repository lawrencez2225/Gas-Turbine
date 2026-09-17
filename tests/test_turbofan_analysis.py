"""Contract tests for two-dimensional turbofan parametric maps."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import gas_turbine_cycle.turbofan_analysis as analysis
from gas_turbine_cycle.atmosphere import resolve_ambient
from gas_turbine_cycle.turbofan_analysis import (
    altitude_mach_map,
    bpr_fpr_map,
    opr_tit_map,
)
from gas_turbine_cycle.turbofan_models import TurbofanInputs


def valid_result(candidate: TurbofanInputs, **_kwargs):
    """Return a deterministic valid whole-engine result for one candidate."""
    return SimpleNamespace(
        valid=True,
        issues=(),
        thrust=SimpleNamespace(net_thrust_n=100_000.0),
        metrics=SimpleNamespace(
            specific_thrust_n_per_kg_s=200.0 + candidate.bypass_ratio,
            tsfc_kg_per_kn_h=40.0,
        ),
    )


def test_bpr_fpr_map_orients_axes_and_masks_invalid_points() -> None:
    candidates = []

    def fake_solver(candidate, **kwargs):
        assert kwargs == {"combustion": combustion}
        candidates.append(
            (candidate.fan_pressure_ratio, candidate.bypass_ratio)
        )
        invalid = candidate.fan_pressure_ratio == 2.2
        result = valid_result(candidate)
        return SimpleNamespace(
            valid=not invalid,
            issues=("LPT_INSUFFICIENT_ENTHALPY",) if invalid else (),
            thrust=result.thrust,
            metrics=result.metrics,
        )

    combustion = object()
    result = bpr_fpr_map(
        TurbofanInputs(),
        bypass_ratios=[0.0, 8.0],
        fan_pressure_ratios=[1.2, 2.2],
        combustion=combustion,
        solver=fake_solver,
    )

    assert result.kind == "bpr_fpr"
    assert result.x_name == "fan_pressure_ratio"
    assert result.y_name == "bypass_ratio"
    np.testing.assert_array_equal(result.x_values, [1.2, 2.2])
    np.testing.assert_array_equal(result.y_values, [0.0, 8.0])
    assert result.net_thrust_kn.shape == (2, 2)
    assert result.valid_mask.tolist() == [[True, False], [True, False]]
    assert result.issue_counts == (("LPT_INSUFFICIENT_ENTHALPY", 2),)
    assert candidates == [(1.2, 0.0), (2.2, 0.0), (1.2, 8.0), (2.2, 8.0)]


def test_other_maps_orient_candidate_fields_and_metadata() -> None:
    opr_tit_candidates = []
    altitude_mach_candidates = []

    def opr_tit_solver(candidate, **_kwargs):
        opr_tit_candidates.append(
            (
                candidate.overall_pressure_ratio,
                candidate.turbine_inlet_temperature_k,
            )
        )
        return valid_result(candidate)

    def altitude_mach_solver(candidate, **_kwargs):
        altitude_mach_candidates.append(
            (candidate.flight_mach, candidate.altitude_m)
        )
        return valid_result(candidate)

    opr_tit = opr_tit_map(
        TurbofanInputs(),
        overall_pressure_ratios=[2.0, 60.0],
        turbine_inlet_temperatures_k=[1000.0, 1800.0],
        solver=opr_tit_solver,
    )
    altitude_mach = altitude_mach_map(
        TurbofanInputs(),
        flight_mach_numbers=[0.0, 0.9],
        altitudes_m=[0.0, 15_000.0],
        solver=altitude_mach_solver,
    )

    assert (opr_tit.kind, opr_tit.x_name, opr_tit.y_name) == (
        "opr_tit",
        "overall_pressure_ratio",
        "turbine_inlet_temperature_k",
    )
    assert opr_tit_candidates == [
        (2.0, 1000.0),
        (60.0, 1000.0),
        (2.0, 1800.0),
        (60.0, 1800.0),
    ]
    assert (
        altitude_mach.kind,
        altitude_mach.x_name,
        altitude_mach.y_name,
    ) == (
        "altitude_mach",
        "flight_mach",
        "altitude_m",
    )
    assert altitude_mach_candidates == [
        (0.0, 0.0),
        (0.9, 0.0),
        (0.0, 15_000.0),
        (0.9, 15_000.0),
    ]


def test_maps_keep_manual_design_sweeps_but_use_isa_for_altitude() -> None:
    seen_modes = []

    def ambient_sensitive_solver(candidate, **_kwargs):
        seen_modes.append(candidate.ambient_mode)
        ambient = resolve_ambient(candidate)
        return SimpleNamespace(
            valid=True,
            issues=(),
            thrust=SimpleNamespace(net_thrust_n=ambient.pressure_pa),
            metrics=SimpleNamespace(
                specific_thrust_n_per_kg_s=1.0,
                tsfc_kg_per_kn_h=1.0,
            ),
        )

    manual_inputs = TurbofanInputs(
        ambient_mode="manual",
        manual_ambient_temperature_k=300.0,
        manual_ambient_pressure_pa=90_000.0,
    )
    bpr_fpr_map(
        manual_inputs,
        bypass_ratios=[8.0],
        fan_pressure_ratios=[1.5],
        solver=ambient_sensitive_solver,
    )
    opr_tit_map(
        manual_inputs,
        overall_pressure_ratios=[30.0],
        turbine_inlet_temperatures_k=[1_700.0],
        solver=ambient_sensitive_solver,
    )
    altitude_map = altitude_mach_map(
        manual_inputs,
        altitudes_m=[0.0, 15_000.0],
        flight_mach_numbers=[0.0],
        solver=ambient_sensitive_solver,
    )

    assert seen_modes == ["manual", "manual", "isa", "isa"]
    assert altitude_map.net_thrust_kn[:, 0] == pytest.approx(
        [101.325, 12.045], rel=5e-4
    )


def test_invalid_cells_are_nan_and_valid_thrust_is_converted_to_kn() -> None:
    def fake_solver(candidate, **_kwargs):
        if candidate.fan_pressure_ratio == 2.2:
            return SimpleNamespace(
                valid=False,
                issues=("Z_ISSUE", "A_ISSUE"),
                thrust=SimpleNamespace(net_thrust_n=999_000.0),
                metrics=SimpleNamespace(
                    specific_thrust_n_per_kg_s=999.0,
                    tsfc_kg_per_kn_h=999.0,
                ),
            )
        return valid_result(candidate)

    result = bpr_fpr_map(
        TurbofanInputs(),
        bypass_ratios=[0.0],
        fan_pressure_ratios=[1.2, 2.2],
        solver=fake_solver,
    )

    assert result.net_thrust_kn[0, 0] == 100.0
    for values in (
        result.net_thrust_kn,
        result.specific_thrust_n_per_kg_s,
        result.tsfc_kg_per_kn_h,
    ):
        assert np.isnan(values[0, 1])
    assert result.issue_counts == (("A_ISSUE", 1), ("Z_ISSUE", 1))


@pytest.mark.parametrize("resolution", (21, 31, 41, 61))
def test_allowed_resolutions_create_square_default_grids(
    resolution: int,
) -> None:
    maps = (
        (bpr_fpr_map, (1.01, 2.2), (0.0, 20.0)),
        (opr_tit_map, (2.0, 60.0), (1000.0, 1800.0)),
        (altitude_mach_map, (0.0, 0.9), (0.0, 15_000.0)),
    )

    for map_function, x_endpoints, y_endpoints in maps:
        result = map_function(
            TurbofanInputs(), resolution=resolution, solver=valid_result
        )
        assert result.net_thrust_kn.shape == (resolution, resolution)
        assert (result.x_values[0], result.x_values[-1]) == x_endpoints
        assert (result.y_values[0], result.y_values[-1]) == y_endpoints


def test_resolution_must_be_allowed_even_with_custom_axes() -> None:
    with pytest.raises(ValueError, match="resolution"):
        bpr_fpr_map(
            TurbofanInputs(),
            bypass_ratios=[0.0],
            fan_pressure_ratios=[1.2],
            resolution=30,
            solver=valid_result,
        )


def test_base_inputs_are_validated_before_grid_or_backend_work(
    monkeypatch,
) -> None:
    def fail():
        pytest.fail("invalid base inputs must not construct a backend")

    monkeypatch.setattr(analysis, "create_default_combustion_backend", fail)

    with pytest.raises(TypeError, match="base_inputs"):
        bpr_fpr_map(object(), resolution=30)


def test_resolution_uses_integer_index_semantics() -> None:
    class IndexableResolution:
        def __index__(self) -> int:
            return 21

    result = bpr_fpr_map(
        TurbofanInputs(),
        resolution=IndexableResolution(),
        solver=valid_result,
    )
    assert result.valid_mask.shape == (21, 21)

    for invalid_resolution in (True, 31.0):
        with pytest.raises(ValueError, match="resolution"):
            bpr_fpr_map(
                TurbofanInputs(),
                resolution=invalid_resolution,
                solver=valid_result,
            )


def test_default_combustion_backend_is_created_once_and_reused(
    monkeypatch,
) -> None:
    backend = object()
    factory_calls = []
    seen_backends = []

    def fake_factory():
        factory_calls.append(True)
        return backend

    def fake_whole_engine_solver(candidate, *, combustion):
        seen_backends.append(combustion)
        return valid_result(candidate)

    monkeypatch.setattr(
        analysis, "create_default_combustion_backend", fake_factory
    )
    monkeypatch.setattr(analysis, "solve_turbofan", fake_whole_engine_solver)

    analysis.bpr_fpr_map(
        TurbofanInputs(),
        bypass_ratios=[0.0, 8.0],
        fan_pressure_ratios=[1.2, 1.4],
        solver=fake_whole_engine_solver,
    )

    assert len(factory_calls) == 1
    assert len(seen_backends) == 4
    assert all(
        candidate_backend is backend for candidate_backend in seen_backends
    )


@pytest.mark.parametrize(
    ("map_function", "kwargs"),
    (
        (bpr_fpr_map, {"bypass_ratios": []}),
        (bpr_fpr_map, {"fan_pressure_ratios": [[1.2, 1.3]]}),
        (bpr_fpr_map, {"fan_pressure_ratios": [np.inf]}),
        (bpr_fpr_map, {"bypass_ratios": [-0.1]}),
        (bpr_fpr_map, {"fan_pressure_ratios": [2.21]}),
        (opr_tit_map, {"overall_pressure_ratios": [1.99]}),
        (opr_tit_map, {"turbine_inlet_temperatures_k": [1800.1]}),
        (altitude_mach_map, {"flight_mach_numbers": [0.91]}),
        (altitude_mach_map, {"altitudes_m": [15_001.0]}),
    ),
)
def test_explicit_axes_must_be_valid(map_function, kwargs) -> None:
    with pytest.raises(ValueError):
        map_function(TurbofanInputs(), solver=valid_result, **kwargs)


def test_scan_does_not_mutate_inputs_or_caller_axes() -> None:
    base_inputs = TurbofanInputs(bypass_ratio=7.5, fan_pressure_ratio=1.45)
    original_inputs = asdict(base_inputs)
    bypass_ratios = np.array([0.0, 8.0])
    fan_pressure_ratios = np.array([1.2, 2.0])
    original_bypass_ratios = bypass_ratios.copy()
    original_fan_pressure_ratios = fan_pressure_ratios.copy()

    result = bpr_fpr_map(
        base_inputs,
        bypass_ratios=bypass_ratios,
        fan_pressure_ratios=fan_pressure_ratios,
        solver=valid_result,
    )

    assert asdict(base_inputs) == original_inputs
    np.testing.assert_array_equal(bypass_ratios, original_bypass_ratios)
    np.testing.assert_array_equal(
        fan_pressure_ratios, original_fan_pressure_ratios
    )
    assert not np.shares_memory(result.x_values, fan_pressure_ratios)
    assert not np.shares_memory(result.y_values, bypass_ratios)


def test_analysis_source_never_calls_finite_rate_combustion() -> None:
    source = Path("src/gas_turbine_cycle/turbofan_analysis.py").read_text(
        encoding="utf-8"
    )

    assert "solve_finite_rate" not in source


def test_map_keeps_thrust_when_efficiency_split_is_not_applicable():
    from gas_turbine_cycle.turbofan import solve_turbofan
    from gas_turbine_cycle.verification import CaloricBurner, PerfectGas

    def caloric_solver(inputs, **kwargs):
        return solve_turbofan(inputs, air_properties=PerfectGas(), **kwargs)

    result = opr_tit_map(
        TurbofanInputs(flight_mach=0.9, bypass_ratio=0.0),
        overall_pressure_ratios=[25.0],
        turbine_inlet_temperatures_k=[1000.0],
        combustion=CaloricBurner(),
        solver=caloric_solver,
    )
    assert result.valid_mask.tolist() == [[True]]
    assert result.net_thrust_kn[0, 0] == pytest.approx(0.43124588865461556)
    assert np.isfinite(result.tsfc_kg_per_kn_h[0, 0])
    assert not result.issue_counts
