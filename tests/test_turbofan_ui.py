"""Contracts for pure turbofan research-table builders."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gas_turbine_cycle.turbofan import solve_turbofan
from gas_turbine_cycle.turbofan_models import (
    STATION_ORDER,
    FiniteRatePoint,
    FiniteRateResult,
    TurbofanInputs,
    TurbofanMapData,
)
from gas_turbine_cycle.turbofan_ui import (
    equilibrium_species_table,
    finite_rate_table,
    input_assumptions_payload,
    map_table,
    metrics_table,
    nozzle_table,
    spool_table,
    station_table,
    thrust_table,
)
from tests.turbofan_fakes import ConstantIdealGasBackend, StubCombustionBackend


@pytest.fixture
def solved_result():
    return solve_turbofan(
        TurbofanInputs(flight_mach=0.3),
        air_properties=ConstantIdealGasBackend(),
        combustion=StubCombustionBackend(
            fuel_air_ratio=0.025,
            gas=ConstantIdealGasBackend(cp_j_per_kg_k=1_150.0, gamma=1.33),
        ),
    )


def test_input_payload_is_strict_json_ready_and_uses_si_names() -> None:
    inputs = TurbofanInputs(overall_pressure_ratio=42.0)

    payload = input_assumptions_payload(inputs)

    assert payload["model"] == "two-spool separate-flow turbofan"
    assert payload["unit_system"] == "SI"
    assert payload["overall_pressure_ratio"] == pytest.approx(42.0)
    assert payload["core_air_mass_flow_kg_s"] == pytest.approx(50.0)
    json.dumps(payload, allow_nan=False)


def test_input_payload_includes_mechanism_and_explicit_study_assumptions() -> (
    None
):
    payload = input_assumptions_payload(
        TurbofanInputs(fuel_temperature_k=315.0), "ndodecane-reitz"
    )

    assert payload["mechanism"]["display_name"] == "nDodecane-Reitz"
    assert payload["mechanism"]["scientific_limits"]["excluded_physics"] == [
        "spray/atomization",
        "droplet evaporation",
        "spatial mixing",
        "combustor/flame-tube flow field",
        "wall heat transfer",
    ]
    assumptions = payload["study_assumptions"]
    assert assumptions["fuel_temperature"] == {
        "value_k": 315.0,
        "default_k": 300.0,
        "dashboard_control": False,
        "source": "TurbofanInputs fixed/default assumption",
    }
    assert assumptions["nominal_residence_time"]["is_nominal"] is False
    assert "reactor mass" in assumptions["nominal_residence_time"]["reason"]
    limits = assumptions["ui_enforced_research_domain_limits"]
    assert limits["core_air_mass_flow_kg_s"] == [5.0, 200.0]
    assert limits["note"].startswith("UI-enforced study limits")
    json.dumps(payload, allow_nan=False)


def test_station_table_preserves_standard_order_and_explicit_units(
    solved_result,
) -> None:
    frame = station_table(solved_result)

    assert isinstance(frame, pd.DataFrame)
    assert tuple(frame["station"]) == STATION_ORDER
    assert {
        "temperature_K",
        "pressure_kPa",
        "enthalpy_kJ_per_kg",
        "entropy_kJ_per_kg_K",
        "density_kg_per_m3",
        "speed_of_sound_m_per_s",
        "cp_kJ_per_kg_K",
        "cv_kJ_per_kg_K",
        "gamma_dimensionless",
    } <= set(frame.columns)
    row = frame.loc[frame["station"] == "3"].iloc[0]
    assert row["pressure_kPa"] == pytest.approx(
        solved_result.station("3").pressure_pa / 1_000.0
    )


def test_spool_nozzle_and_thrust_tables_close_engine_ledgers(
    solved_result,
) -> None:
    spools = spool_table(solved_result)
    nozzles = nozzle_table(solved_result)
    thrust = thrust_table(solved_result)

    assert tuple(spools["spool"]) == ("high", "low")
    assert tuple(nozzles["nozzle"]) == ("core", "bypass")
    assert "turbine_gas_power_MW" in spools
    assert "relative_residual_dimensionless" in spools
    assert "gross_momentum_thrust_kN" in nozzles
    assert "efficiency_dimensionless" in nozzles
    assert "exit_mach_number_dimensionless" in nozzles
    assert spools.loc[0, "turbine_gas_power_MW"] == pytest.approx(
        solved_result.high_spool.turbine_gas_power_j_per_kg_core_air
        * solved_result.inputs.core_air_mass_flow_kg_s
        / 1.0e6
    )
    contributions = thrust.loc[thrust["role"] == "contribution", "value_kN"]
    net = thrust.loc[thrust["component"] == "net_thrust", "value_kN"].item()
    assert contributions.sum() == pytest.approx(net)


def test_metrics_table_reports_values_with_units(solved_result) -> None:
    frame = metrics_table(solved_result)
    indexed = frame.set_index("metric")

    assert tuple(frame.columns) == ("metric", "value", "unit")
    assert indexed.loc["net_thrust", "unit"] == "kN"
    assert indexed.loc["net_thrust", "value"] == pytest.approx(
        solved_result.thrust.net_thrust_n / 1_000.0
    )
    assert indexed.loc["tsfc", "unit"] == "kg/(kN h)"
    assert indexed.loc["overall_efficiency", "unit"] == "%"


def test_metrics_table_exports_missing_split_with_reason(solved_result):
    from gas_turbine_cycle.exports import csv_bytes

    result = replace(
        solved_result,
        metrics=replace(
            solved_result.metrics,
            thermal_efficiency=None,
            propulsive_efficiency=None,
            efficiency_split_note="Finite fuel-mass split is not applicable.",
        ),
    )
    default_table = metrics_table(result)
    assert tuple(default_table.columns) == ("metric", "value", "unit")
    frame = metrics_table(result, include_notes=True).set_index("metric")
    for name in ("thermal_efficiency", "propulsive_efficiency"):
        assert pd.isna(frame.loc[name, "value"])
        assert "not applicable" in frame.loc[name, "note"]
    assert frame.loc["overall_efficiency", "value"] > 0
    assert b"not applicable" in csv_bytes(frame.reset_index())


def test_equilibrium_species_table_omits_unsupported_nox_family(
    solved_result,
) -> None:
    combustion = replace(
        solved_result.combustion,
        supports_nox=False,
        mole_fractions=(("N2", 0.75), ("CO", 2.0e-4), ("NO", 1.0e-5)),
        mass_fractions=(("N2", 0.76), ("CO", 1.8e-4), ("NO", 1.2e-5)),
    )

    frame = equilibrium_species_table(combustion)

    assert tuple(frame["species"]) == ("N2", "CO")
    assert "NO" not in set(frame["species"])
    assert {
        "mole_fraction_mol_per_mol",
        "mass_fraction_kg_per_kg",
        "mole_percent",
        "mass_percent",
    } <= set(frame.columns)


def test_finite_rate_table_unions_species_and_preserves_reaction_details() -> (
    None
):
    result = FiniteRateResult(
        points=(
            FiniteRatePoint(
                residence_time_s=1.0e-3,
                primary_air_fraction=0.45,
                primary_temperature_k=2_000.0,
                diluted_temperature_k=1_700.0,
                heat_release_rate_w_per_m3=2.0e8,
                wet_ppm=(("CO", 100.0),),
                dry_ppm=(("CO", 110.0), ("NOx", 12.0)),
                emission_indices_g_per_kg_fuel=(("CO", 4.0),),
                reaction_heat_contributions_w_per_m3=(("R1", 1.5e8),),
            ),
            FiniteRatePoint(
                residence_time_s=2.0e-3,
                primary_air_fraction=0.45,
                primary_temperature_k=float("nan"),
                diluted_temperature_k=float("nan"),
                heat_release_rate_w_per_m3=float("nan"),
                wet_ppm=(),
                dry_ppm=(),
                emission_indices_g_per_kg_fuel=(),
                reaction_heat_contributions_w_per_m3=(),
                issues=("FINITE_RATE_NOT_CONVERGED",),
            ),
        ),
        mechanism_key="fixture",
        supports_nox=True,
        disclaimer="screening only",
    )

    frame = finite_rate_table(result)

    assert "primary_air_fraction_kg_per_kg" in frame
    assert tuple(frame["residence_time_s"]) == (1.0e-3, 2.0e-3)
    assert {"wet_CO_ppm", "dry_CO_ppm", "dry_NOx_ppm"} <= set(frame.columns)
    assert np.isnan(frame.loc[1, "dry_CO_ppm"])
    assert json.loads(frame.loc[0, "reaction_heat_W_per_m3_json"]) == {
        "R1": 1.5e8
    }
    assert frame.loc[1, "issues"] == "FINITE_RATE_NOT_CONVERGED"


def test_map_table_flattens_y_rows_x_columns_and_forces_issue_mask() -> None:
    data = TurbofanMapData(
        kind="opr_tit",
        x_name="overall_pressure_ratio",
        y_name="turbine_inlet_temperature_k",
        x_values=np.array([2.0, 60.0]),
        y_values=np.array([1_000.0, 1_800.0]),
        net_thrust_kn=np.array([[90.0, 999.0], [110.0, 120.0]]),
        specific_thrust_n_per_kg_s=np.array([[180.0, 999.0], [220.0, 240.0]]),
        tsfc_kg_per_kn_h=np.array([[42.0, 999.0], [37.0, 36.0]]),
        valid_mask=np.array([[True, False], [True, True]]),
        issue_counts=(("INVALID_CELL", 1),),
    )

    frame = map_table(data)

    assert tuple(
        frame[["x_value", "y_value"]].itertuples(index=False, name=None)
    ) == (
        (2.0, 1_000.0),
        (60.0, 1_000.0),
        (2.0, 1_800.0),
        (60.0, 1_800.0),
    )
    assert not bool(frame.loc[1, "valid"])
    assert bool(frame.loc[1, "issue_mask"])
    assert np.isnan(frame.loc[1, "net_thrust_kN"])
    assert json.loads(frame.loc[1, "issue_counts_json"]) == {"INVALID_CELL": 1}


def test_table_module_is_pure_and_does_not_run_models() -> None:
    source = Path("src/gas_turbine_cycle/turbofan_ui.py").read_text(
        encoding="utf-8"
    )

    assert "streamlit" not in source
    assert "solve_turbofan" not in source
    assert "solve_finite_rate" not in source
