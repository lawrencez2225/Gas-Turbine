"""Contracts for immutable turbofan domain models."""

from dataclasses import FrozenInstanceError

import pytest

from gas_turbine_cycle.turbofan_models import TurbofanInputs
from tests.turbofan_fakes import ConstantIdealGasBackend


def test_turbofan_defaults_match_approved_design_point() -> None:
    """The public input defaults represent the approved sea-level design point."""
    inputs = TurbofanInputs()

    assert inputs.core_air_mass_flow_kg_s == 50.0
    assert inputs.bypass_ratio == 8.0
    assert inputs.fan_pressure_ratio == 1.5
    assert inputs.overall_pressure_ratio == 30.0
    assert inputs.turbine_inlet_temperature_k == 1700.0


def test_flow_station_is_immutable() -> None:
    """Flow stations are value objects and cannot be changed in place."""
    station = ConstantIdealGasBackend().state_tp(
        "0", temperature_k=288.15, pressure_pa=101_325.0, kind="static"
    )

    with pytest.raises(FrozenInstanceError):
        station.temperature_k = 300.0
