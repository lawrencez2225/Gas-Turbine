"""Structural contracts for interactive and publication turbofan figures."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from gas_turbine_cycle.turbofan import solve_turbofan
from gas_turbine_cycle.turbofan_figures import (
    matplotlib_equilibrium_species,
    matplotlib_spool_balance,
    matplotlib_station_conditions,
    matplotlib_thrust_breakdown,
    matplotlib_turbofan_map,
    plotly_equilibrium_species,
    plotly_finite_rate,
    plotly_nozzle_operating_points,
    plotly_spool_power,
    plotly_station_conditions,
    plotly_thrust_waterfall,
    plotly_turbofan_map,
)
from gas_turbine_cycle.turbofan_models import (
    STATION_ORDER,
    FiniteRatePoint,
    FiniteRateResult,
    TurbofanInputs,
    TurbofanMapData,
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


@pytest.fixture
def combustion_result(solved_result):
    return replace(
        solved_result.combustion,
        supports_nox=True,
        mole_fractions=(
            ("N2", 0.70),
            ("O2", 0.11),
            ("CO2", 0.10),
            ("H2O", 0.0897),
            ("CO", 2.0e-4),
            ("NO", 6.0e-5),
            ("NO2", 2.0e-5),
            ("N2O", 1.0e-5),
            ("NOx", 8.0e-5),
        ),
    )


@pytest.fixture
def finite_rate_result() -> FiniteRateResult:
    points = tuple(
        FiniteRatePoint(
            residence_time_s=time_s,
            primary_air_fraction=0.46,
            primary_temperature_k=temperature_k,
            diluted_temperature_k=1_700.0,
            heat_release_rate_w_per_m3=2.0e8,
            wet_ppm=(("CO", co_ppm), ("NOx", nox_ppm)),
            dry_ppm=(("CO", co_ppm * 1.1), ("NOx", nox_ppm * 1.1)),
            emission_indices_g_per_kg_fuel=(),
            reaction_heat_contributions_w_per_m3=(),
        )
        for time_s, temperature_k, co_ppm, nox_ppm in (
            (1.0e-4, 1_850.0, 900.0, 4.0),
            (1.0e-3, 1_980.0, 180.0, 12.0),
            (1.0e-2, 2_030.0, 45.0, 31.0),
        )
    )
    return FiniteRateResult(
        points=points,
        mechanism_key="fixture",
        supports_nox=True,
        disclaimer="screening model",
    )


@pytest.fixture
def map_data() -> TurbofanMapData:
    valid = np.array([[True, False, True], [True, True, True]], dtype=bool)
    return TurbofanMapData(
        kind="opr_tit",
        x_name="overall_pressure_ratio",
        y_name="turbine_inlet_temperature_k",
        x_values=np.array([2.0, 30.0, 60.0]),
        y_values=np.array([1_000.0, 1_800.0]),
        net_thrust_kn=np.array([[90.0, 100.0, 95.0], [110.0, 130.0, 120.0]]),
        specific_thrust_n_per_kg_s=np.array(
            [[180.0, 200.0, 190.0], [220.0, 260.0, 240.0]]
        ),
        tsfc_kg_per_kn_h=np.array([[42.0, 40.0, 41.0], [37.0, 35.0, 36.0]]),
        valid_mask=valid,
        issue_counts=(("NOZZLE_INVALID", 1),),
    )


def test_station_chart_preserves_standard_order_and_log_pressure(
    solved_result,
) -> None:
    reverse_order = dict(reversed(tuple(solved_result.stations.items())))
    figure = plotly_station_conditions(
        replace(solved_result, stations=reverse_order)
    )

    assert list(figure.data[0].x) == list(STATION_ORDER)
    assert list(figure.data[1].x) == list(STATION_ORDER)
    assert figure.data[0].mode == "markers"
    assert figure.data[1].mode == "markers"
    assert tuple(figure.data[2].x) == (
        "0",
        "2",
        "13",
        "25",
        "3",
        "4",
        "45",
        "5",
        "7",
        "8",
    )
    assert tuple(figure.data[4].x) == ("13", "17", "18")
    assert figure.layout.yaxis2.type == "log"
    assert figure.layout.yaxis.title.text == "Station temperature, T or Tt [K]"
    assert figure.layout.yaxis2.title.text == "Station pressure, p or Pt [kPa]"


def test_thrust_waterfall_closes_to_net_thrust(solved_result) -> None:
    figure = plotly_thrust_waterfall(solved_result)
    trace = figure.data[0]

    assert trace.type == "waterfall"
    assert list(trace.measure) == [
        "relative",
        "relative",
        "relative",
        "relative",
        "total",
    ]
    assert tuple(trace.y[:-1]) == pytest.approx(
        (
            solved_result.core_nozzle.gross_momentum_thrust_n / 1_000.0,
            solved_result.bypass_nozzle.gross_momentum_thrust_n / 1_000.0,
            solved_result.thrust.pressure_thrust_n / 1_000.0,
            -solved_result.thrust.ram_drag_n / 1_000.0,
        )
    )
    assert trace.y[-1] == pytest.approx(
        solved_result.thrust.net_thrust_n / 1_000.0
    )


def test_nozzle_chart_labels_both_nozzles_and_choke_state(
    solved_result,
) -> None:
    result = replace(
        solved_result,
        bypass_nozzle=replace(solved_result.bypass_nozzle, choked=False),
    )

    figure = plotly_nozzle_operating_points(result)
    labels = tuple(str(value) for value in figure.data[0].x)

    assert any(
        "Core nozzle" in label and "CHOKED" in label for label in labels
    )
    assert any(
        "Bypass nozzle" in label and "UNCHOKED" in label for label in labels
    )


def test_nozzle_chart_handles_missing_critical_and_exit_states(
    solved_result,
) -> None:
    result = replace(
        solved_result,
        bypass_nozzle=replace(
            solved_result.bypass_nozzle,
            exit=None,
            choked=False,
            critical_pressure_pa=None,
            exit_mach_number=0.0,
        ),
    )

    figure = plotly_nozzle_operating_points(result)

    assert np.isnan(float(figure.data[1].y[1]))
    assert np.isnan(float(figure.data[2].y[1]))
    assert figure.data[4].y[1] == pytest.approx(0.0)


def test_spool_sankey_closes_each_power_balance(solved_result) -> None:
    figure = plotly_spool_power(solved_result)
    trace = figure.data[0]
    values = np.asarray(trace.link.value, dtype=float)

    assert trace.type == "sankey"
    assert list(trace.node.label) == [
        "HPT gas power",
        "Delivered to HPC",
        "HP mechanical loss",
        "LPT gas power",
        "Delivered to fan",
        "LP mechanical loss",
    ]
    power_scale = solved_result.inputs.core_air_mass_flow_kg_s / 1.0e6
    assert values[:2].sum() == pytest.approx(
        solved_result.high_spool.turbine_gas_power_j_per_kg_core_air
        * power_scale
    )
    assert values[2:].sum() == pytest.approx(
        solved_result.low_spool.turbine_gas_power_j_per_kg_core_air
        * power_scale
    )


def test_species_charts_use_linear_major_and_log_trace_axes(
    combustion_result,
) -> None:
    figure = plotly_equilibrium_species(combustion_result)

    assert set(figure.data[0].x) == {"N2", "O2", "CO2", "H2O"}
    assert {"CO", "NO", "NO2", "N2O", "NOx"} <= set(figure.data[1].x)
    assert figure.layout.yaxis.type == "linear"
    assert figure.layout.yaxis2.type == "log"


def test_fallback_species_and_finite_rate_omit_nox(
    combustion_result, finite_rate_result
) -> None:
    fallback_equilibrium = replace(combustion_result, supports_nox=False)
    fallback_finite_rate = replace(finite_rate_result, supports_nox=False)

    equilibrium_figure = plotly_equilibrium_species(fallback_equilibrium)
    finite_rate_figure = plotly_finite_rate(fallback_finite_rate)
    equilibrium_labels = {
        str(value) for trace in equilibrium_figure.data for value in trace.x
    }
    finite_rate_names = {str(trace.name) for trace in finite_rate_figure.data}

    assert {"NO", "NO2", "N2O", "NOx"}.isdisjoint(equilibrium_labels)
    assert "NOx (dry)" not in finite_rate_names
    assert finite_rate_figure.layout.xaxis.type == "log"
    assert finite_rate_figure.layout.xaxis2.type == "log"


def test_plotly_map_preserves_invalid_cells_as_nan(map_data) -> None:
    figure = plotly_turbofan_map(map_data, metric="tsfc_kg_per_kn_h")
    values = np.asarray(figure.data[0].z, dtype=float)

    assert figure.data[0].type == "contour"
    assert values.shape == (2, 3)
    assert np.isnan(values[0, 1])
    assert figure.layout.xaxis.title.text.startswith("Overall pressure ratio")
    assert figure.layout.yaxis.title.text.startswith(
        "Turbine entry temperature"
    )


def test_map_rejects_unknown_metric(map_data) -> None:
    with pytest.raises(ValueError, match="metric must be one of"):
        plotly_turbofan_map(map_data, metric="made_up_metric")


def test_matplotlib_figure_family_uses_constrained_layout(
    solved_result, combustion_result, map_data
) -> None:
    figures = (
        matplotlib_station_conditions(solved_result),
        matplotlib_thrust_breakdown(solved_result),
        matplotlib_spool_balance(solved_result),
        matplotlib_equilibrium_species(combustion_result),
        matplotlib_turbofan_map(map_data),
    )

    try:
        assert all(isinstance(figure, Figure) for figure in figures)
        assert all(
            figure.get_layout_engine() is not None for figure in figures
        )
        assert figures[0].axes[1].get_yscale() == "log"
        station_lines = figures[0].axes[0].lines
        assert len(station_lines) == 2
        assert tuple(station_lines[0].get_xdata()) == tuple(range(10))
        assert tuple(station_lines[1].get_xdata()) == (2, 10, 11)
        assert figures[3].axes[1].get_yscale() == "log"
    finally:
        for figure in figures:
            plt.close(figure)


def test_figures_module_does_not_solve_physics() -> None:
    source = Path("src/gas_turbine_cycle/turbofan_figures.py").read_text(
        encoding="utf-8"
    )

    assert "solve_turbofan" not in source
    assert "solve_finite_rate" not in source


@pytest.mark.parametrize(
    "render, fixture_name",
    (
        (plotly_station_conditions, "solved_result"),
        (plotly_thrust_waterfall, "solved_result"),
        (plotly_nozzle_operating_points, "solved_result"),
        (plotly_spool_power, "solved_result"),
        (plotly_equilibrium_species, "combustion_result"),
        (plotly_finite_rate, "finite_rate_result"),
        (plotly_turbofan_map, "map_data"),
    ),
)
def test_turbofan_plotly_language_preserves_numerical_results(
    render, fixture_name, request
) -> None:
    result = request.getfixturevalue(fixture_name)
    english = render(result, language="en")
    chinese = render(result, language="zh")
    assert english.layout.title.text != chinese.layout.title.text
    assert len(english.data) == len(chinese.data)
    for english_trace, chinese_trace in zip(
        english.data, chinese.data, strict=True
    ):
        if english_trace.type == "sankey":
            np.testing.assert_array_equal(
                english_trace.link.value, chinese_trace.link.value
            )
        else:
            for coordinate in ("y", "z"):
                english_values = getattr(english_trace, coordinate, None)
                chinese_values = getattr(chinese_trace, coordinate, None)
                if english_values is not None:
                    np.testing.assert_array_equal(
                        english_values, chinese_values
                    )


@pytest.mark.parametrize(
    "render, fixture_name",
    (
        (matplotlib_station_conditions, "solved_result"),
        (matplotlib_thrust_breakdown, "solved_result"),
        (matplotlib_spool_balance, "solved_result"),
        (matplotlib_equilibrium_species, "combustion_result"),
        (matplotlib_turbofan_map, "map_data"),
    ),
)
def test_turbofan_paper_language_preserves_plotted_values(
    render, fixture_name, request
) -> None:
    result = request.getfixturevalue(fixture_name)
    english = render(result, language="en")
    chinese = render(result, language="zh")
    try:
        assert english.axes[0].get_title() != chinese.axes[0].get_title()
        assert len(english.axes) == len(chinese.axes)
        for english_axis, chinese_axis in zip(
            english.axes, chinese.axes, strict=True
        ):
            for english_line, chinese_line in zip(
                english_axis.lines, chinese_axis.lines, strict=True
            ):
                np.testing.assert_array_equal(
                    english_line.get_ydata(), chinese_line.get_ydata()
                )
            for english_bar, chinese_bar in zip(
                english_axis.patches, chinese_axis.patches, strict=True
            ):
                assert english_bar.get_height() == chinese_bar.get_height()
            for english_mesh, chinese_mesh in zip(
                english_axis.collections,
                chinese_axis.collections,
                strict=True,
            ):
                np.testing.assert_array_equal(
                    english_mesh.get_array(), chinese_mesh.get_array()
                )
    finally:
        plt.close(english)
        plt.close(chinese)
