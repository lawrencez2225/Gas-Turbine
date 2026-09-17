"""Physical input and residence-time contracts for the Cantera combustor."""

from dataclasses import replace

import cantera as ct
import pytest

import gas_turbine_cycle.combustion as combustion_module
import gas_turbine_cycle.turbofan as turbofan_module
from gas_turbine_cycle.combustion import (
    CanteraCombustionBackend,
    solve_finite_rate,
)
from gas_turbine_cycle.mechanisms import MechanismSpec
from gas_turbine_cycle.turbofan import solve_turbofan
from gas_turbine_cycle.turbofan_models import TurbofanInputs


@pytest.fixture
def methane_backend():
    mechanism = MechanismSpec(
        key="gri30-methane",
        input_file="gri30.yaml",
        phase_name=None,
        fuel_species="CH4",
        oxygen_species="O2",
        nitrogen_species="N2",
        supports_nox=True,
        expected_species=53,
        expected_reactions=325,
    )
    return CanteraCombustionBackend(mechanism)


@pytest.fixture
def combustor_inputs(methane_backend):
    inlet = methane_backend.state_tp(
        "3", temperature_k=750.0, pressure_pa=2_100_000.0
    )
    return {
        "inlet": inlet,
        "outlet_pressure_pa": 1_995_000.0,
        "target_temperature_k": 1700.0,
        "fuel_temperature_k": 300.0,
        "combustion_efficiency": 0.99,
        "fuel_lhv_j_per_kg": 50.0e6,
    }


@pytest.mark.parametrize("local_phi", [0.5, 0.8])
def test_requested_residence_time_matches_steady_mass_over_flow(
    monkeypatch, methane_backend, combustor_inputs, local_phi
):
    """Include the extinguished branch, where initial mass is misleading."""
    equilibrium = methane_backend.solve_equilibrium(**combustor_inputs)
    assert equilibrium.valid, equilibrium.issues
    monkeypatch.setattr(
        combustion_module,
        "resolve_mechanism",
        lambda _choice: methane_backend.mechanism,
    )
    real_controller = ct.MassFlowController
    captured = []

    def capture_controller(upstream, downstream, *args, **kwargs):
        assert callable(kwargs["mdot"])
        controller = real_controller(upstream, downstream, *args, **kwargs)
        captured.append((downstream, controller))
        return controller

    monkeypatch.setattr(ct, "MassFlowController", capture_controller)
    requested_times_s = (1.0e-4, 2.0e-3, 5.0e-2)
    result = solve_finite_rate(
        equilibrium,
        inlet_air=combustor_inputs["inlet"],
        local_equivalence_ratio=local_phi,
        residence_times_s=requested_times_s,
    )
    assert not result.issues
    assert len(result.points) == len(captured) == len(requested_times_s)
    for point, (reactor, controller), requested in zip(
        result.points, captured, requested_times_s, strict=True
    ):
        assert not point.issues
        assert point.residence_time_s == requested
        actual_residence_time_s = reactor.mass / controller.mass_flow_rate
        assert actual_residence_time_s == pytest.approx(requested, rel=1e-7)


@pytest.mark.parametrize(
    "field,value",
    [
        ("combustion_efficiency", 0.0),
        ("combustion_efficiency", -0.1),
        ("combustion_efficiency", 1.2),
        ("outlet_pressure_pa", 0.0),
        ("outlet_pressure_pa", -1.0),
        ("outlet_pressure_pa", 2_100_001.0),
        ("target_temperature_k", 0.0),
        ("target_temperature_k", -1.0),
        ("target_temperature_k", 750.0),
        ("fuel_temperature_k", 0.0),
        ("fuel_temperature_k", -1.0),
        ("fuel_lhv_j_per_kg", 0.0),
        ("fuel_lhv_j_per_kg", -1.0),
    ],
)
def test_direct_backend_rejects_unphysical_inputs(
    methane_backend, combustor_inputs, field, value
):
    combustor_inputs[field] = value
    result = methane_backend.solve_equilibrium(**combustor_inputs)
    assert not result.valid
    assert result.outlet is None
    assert result.issues == ("INVALID_INPUT",)


@pytest.mark.parametrize("field", ["temperature_k", "pressure_pa"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_direct_backend_rejects_nonpositive_inlet_state(
    methane_backend, combustor_inputs, field, value
):
    combustor_inputs["inlet"] = replace(
        combustor_inputs["inlet"], **{field: value}
    )
    result = methane_backend.solve_equilibrium(**combustor_inputs)
    assert result.outlet is None
    assert result.issues == ("INVALID_INPUT",)


def test_unity_combustion_efficiency_and_zero_pressure_loss_are_valid(
    methane_backend, combustor_inputs
):
    combustor_inputs.update(
        combustion_efficiency=1.0,
        outlet_pressure_pa=combustor_inputs["inlet"].pressure_pa,
    )
    result = methane_backend.solve_equilibrium(**combustor_inputs)
    assert result.valid, result.issues
    assert result.outlet.temperature_k == pytest.approx(1700.0, abs=0.05)
    assert result.heat_loss_j_per_kg_core_air == 0.0


@pytest.mark.parametrize(
    "field,value",
    [
        ("combustion_efficiency", 0.0),
        ("combustion_efficiency", 1.2),
        ("combustor_pressure_recovery", 0.0),
        ("combustor_pressure_recovery", 1.2),
        ("fuel_temperature_k", 0.0),
        ("fuel_lhv_j_per_kg", 0.0),
        ("turbine_inlet_temperature_k", 0.0),
    ],
)
def test_engine_rejects_combustor_inputs_before_backend_construction(
    monkeypatch, field, value
):
    def unexpected_backend():
        pytest.fail("invalid inputs must be rejected before backend creation")

    monkeypatch.setattr(
        turbofan_module, "CoolPropAirFlowProperties", unexpected_backend
    )
    monkeypatch.setattr(
        turbofan_module,
        "create_default_combustion_backend",
        unexpected_backend,
    )
    result = solve_turbofan(replace(TurbofanInputs(), **{field: value}))
    assert not result.valid
    assert result.issues == ("INVALID_INPUT",)
    assert result.combustion is None
    assert result.metrics is None
    assert not result.stations
