"""Figure contracts for the variable-property Brayton dashboard.

Chart contract: T-s compares actual and ideal solved state paths;
pressure-ratio plots compare efficiency and net work on a shared ordered axis;
performance maps show dense 61 x 61 matrices; energy panels show two exact
additive balances.
All charts use explicit blue/orange/neutral styling and line style or markers
in addition to color. Plot modules receive solved values and never solve
physics.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gas_turbine_cycle.models import StatePoint


@dataclass
class FakeCycle:
    states: dict[str, StatePoint]
    mode: str
    compressor_work_j_per_kg: float
    turbine_work_j_per_kg: float
    net_work_j_per_kg: float
    heat_input_j_per_kg: float
    heat_rejected_j_per_kg: float

    def state(self, label: str) -> StatePoint:
        return self.states[label]


def _state(
    label: str, temperature_k: float, entropy_j_per_kg_k: float
) -> StatePoint:
    return StatePoint(
        label=label,
        temperature_k=temperature_k,
        pressure_pa=101_325.0 if label in {"1", "4"} else 1_013_250.0,
        enthalpy_j_per_kg=temperature_k * 1_050.0,
        entropy_j_per_kg_k=entropy_j_per_kg_k,
        cp_j_per_kg_k=1_050.0,
        cv_j_per_kg_k=760.0,
    )


@pytest.fixture
def cycles() -> tuple[FakeCycle, FakeCycle]:
    actual = FakeCycle(
        states={
            "1": _state("1", 288.15, 1_000.0),
            "2": _state("2", 590.0, 1_080.0),
            "3": _state("3", 1_400.0, 1_600.0),
            "4": _state("4", 770.0, 1_700.0),
        },
        mode="actual",
        compressor_work_j_per_kg=300_000.0,
        turbine_work_j_per_kg=650_000.0,
        net_work_j_per_kg=350_000.0,
        heat_input_j_per_kg=850_000.0,
        heat_rejected_j_per_kg=500_000.0,
    )
    ideal = FakeCycle(
        states={
            "1": _state("1", 288.15, 1_000.0),
            "2": _state("2", 550.0, 1_000.0),
            "3": _state("3", 1_400.0, 1_550.0),
            "4": _state("4", 690.0, 1_550.0),
        },
        mode="ideal",
        compressor_work_j_per_kg=260_000.0,
        turbine_work_j_per_kg=710_000.0,
        net_work_j_per_kg=450_000.0,
        heat_input_j_per_kg=890_000.0,
        heat_rejected_j_per_kg=440_000.0,
    )
    return actual, ideal


def test_plotly_ts_diagram_uses_solved_states_and_relative_entropy(
    cycles,
) -> None:
    spec = importlib.util.find_spec("gas_turbine_cycle.figures")
    assert spec is not None, "missing gas_turbine_cycle.figures"
    figures = importlib.import_module("gas_turbine_cycle.figures")
    actual, ideal = cycles

    chart = figures.plotly_ts_diagram(actual, ideal)

    assert len(chart.data) == 2
    assert [trace.name for trace in chart.data] == ["Actual", "Ideal"]
    assert list(chart.data[0].text) == ["1", "2", "3", "4", "1"]
    assert chart.data[0].x[0] == pytest.approx(0.0)
    assert chart.data[0].x[1] == pytest.approx(0.08)
    assert (
        chart.layout.xaxis.title.text
        == "Relative entropy, s - s1 [kJ/(kg\u00b7K)]"
    )
    assert chart.layout.yaxis.title.text == "Temperature, T [K]"
    assert chart.data[0].line.dash == "solid"
    assert chart.data[1].line.dash == "dash"


@pytest.fixture
def pressure_sweep():
    pressure_ratios = np.linspace(2.0, 60.0, 61)
    return SimpleNamespace(
        pressure_ratios=pressure_ratios,
        thermal_efficiency=0.20 + 0.18 * np.sin(np.linspace(0.0, np.pi, 61)),
        net_work_kj_per_kg=220.0 + 150.0 * np.sin(np.linspace(0.0, np.pi, 61)),
        ideal_thermal_efficiency=0.27
        + 0.20 * np.sin(np.linspace(0.0, np.pi, 61)),
        ideal_net_work_kj_per_kg=280.0
        + 175.0 * np.sin(np.linspace(0.0, np.pi, 61)),
        valid_mask=np.ones(61, dtype=bool),
    )


def test_plotly_pressure_ratio_sweep_has_shared_axis_and_four_curves(
    pressure_sweep,
) -> None:
    figures = importlib.import_module("gas_turbine_cycle.figures")
    chart = figures.plotly_sweep(pressure_sweep, selected_pressure_ratio=10.0)

    assert len(chart.data) == 4
    assert list(chart.data[0].x[[0, -1]]) == pytest.approx([2.0, 60.0])
    assert chart.data[0].line.dash == "solid"
    assert chart.data[1].line.dash == "dash"
    assert chart.layout.yaxis.title.text == "Thermal efficiency, \u03b7th [%]"
    assert chart.layout.yaxis2.title.text == "Net specific work, wnet [kJ/kg]"
    assert (
        chart.layout.xaxis2.title.text == "Compressor pressure ratio, rp [-]"
    )
    assert chart.layout.xaxis.matches == "x2"


@pytest.fixture
def performance_map():
    pressure_ratios = np.linspace(2.0, 60.0, 61)
    temperatures = np.linspace(1_000.0, 1_800.0, 61)
    rp_grid, tit_grid = np.meshgrid(pressure_ratios, temperatures)
    efficiency = (
        0.22
        + 0.18 * np.exp(-(((rp_grid - 24.0) / 18.0) ** 2))
        + 0.00008 * (tit_grid - 1_000.0)
    )
    net_work = (
        190.0
        + 220.0 * np.exp(-(((rp_grid - 18.0) / 20.0) ** 2))
        + 0.18 * (tit_grid - 1_000.0)
    )
    valid = np.ones((61, 61), dtype=bool)
    valid[0, -1] = False
    return SimpleNamespace(
        pressure_ratios=pressure_ratios,
        turbine_inlet_temperatures_k=temperatures,
        thermal_efficiency=efficiency,
        net_work_kj_per_kg=net_work,
        valid_mask=valid,
    )


def test_plotly_heatmaps_show_two_masked_61_by_61_maps(
    performance_map,
) -> None:
    figures = importlib.import_module("gas_turbine_cycle.figures")
    chart = figures.plotly_heatmaps(
        performance_map,
        selected_point=(10.0, 1_400.0),
    )

    assert len(chart.data) == 6
    assert chart.data[0].type == "contour"
    assert chart.data[1].type == "contour"
    assert np.asarray(chart.data[0].z).shape == (61, 61)
    assert np.isnan(np.asarray(chart.data[0].z)[0, -1])
    assert list(chart.data[0].x[[0, -1]]) == pytest.approx([2.0, 60.0])
    assert list(chart.data[0].y[[0, -1]]) == pytest.approx([1_000.0, 1_800.0])
    assert chart.layout.xaxis.title.text == "Compressor pressure ratio, rp [-]"
    assert (
        chart.layout.yaxis.title.text == "Turbine entry temperature, TET [K]"
    )
    assert {trace.name for trace in chart.data[2:]} == {"Selected", "Optimum"}


def test_plotly_energy_sankeys_close_cycle_and_shaft_balances(cycles) -> None:
    figures = importlib.import_module("gas_turbine_cycle.figures")
    actual, _ = cycles

    chart = figures.plotly_energy_sankeys(actual)

    assert len(chart.data) == 2
    assert all(trace.type == "sankey" for trace in chart.data)
    cycle_values = np.asarray(chart.data[0].link.value, dtype=float)
    shaft_values = np.asarray(chart.data[1].link.value, dtype=float)
    assert cycle_values.sum() == pytest.approx(
        actual.heat_input_j_per_kg / 1_000.0
    )
    assert shaft_values.sum() == pytest.approx(
        actual.turbine_work_j_per_kg / 1_000.0
    )
    assert list(chart.data[0].node.label) == ["qin", "wnet", "qout"]
    assert list(chart.data[1].node.label) == ["wt", "wc", "wnet"]
    assert chart.data[0].domain.x[1] < chart.data[1].domain.x[0]


def _paths_frame(cycle: str, entropy_offset: float = 0.0) -> pd.DataFrame:
    endpoints = {
        "1": (1.00 + entropy_offset, 288.15),
        "2": (1.08 + entropy_offset, 590.0),
        "3": (1.60 + entropy_offset, 1_400.0),
        "4": (1.70 + entropy_offset, 770.0),
    }
    rows = []
    for process, start, end in (
        ("1-2", "1", "2"),
        ("2-3", "2", "3"),
        ("3-4", "3", "4"),
        ("4-1", "4", "1"),
    ):
        for index, label in enumerate((start, end)):
            entropy, temperature = endpoints[label]
            rows.append(
                {
                    "cycle": cycle,
                    "process": process,
                    "point_index": index,
                    "state_label": label,
                    "entropy_kj_per_kg_k": entropy,
                    "temperature_k": temperature,
                    "pressure_kpa": (
                        101.325 if label in {"1", "4"} else 1_013.25
                    ),
                }
            )
    return pd.DataFrame(rows)


def test_ts_renderers_accept_precomputed_process_paths() -> None:
    figures = importlib.import_module("gas_turbine_cycle.figures")
    actual_paths = _paths_frame("actual")
    ideal_paths = _paths_frame("ideal", entropy_offset=-0.03)

    interactive = figures.plotly_ts_diagram(actual_paths, ideal_paths)
    paper = figures.matplotlib_ts_diagram(actual_paths, ideal_paths)

    assert len(interactive.data) == 2
    assert interactive.data[0].x[0] == pytest.approx(0.0)
    assert len(paper.axes) == 1
    assert (
        paper.axes[0].get_xlabel()
        == "Relative entropy, s - s1 [kJ/(kg\u00b7K)]"
    )
    assert paper.axes[0].lines[0].get_linestyle() == "-"
    assert paper.axes[0].lines[1].get_linestyle() == "--"


@pytest.mark.parametrize(
    "figure_name, fixture_name",
    (
        ("plotly_ts_diagram", "cycles"),
        ("plotly_sweep", "pressure_sweep"),
        ("plotly_heatmaps", "performance_map"),
        ("plotly_energy_sankeys", "cycles"),
    ),
)
def test_cycle_chart_language_changes_labels_not_values(
    figure_name, fixture_name, request
) -> None:
    figures = importlib.import_module("gas_turbine_cycle.figures")
    data = request.getfixturevalue(fixture_name)
    if figure_name == "plotly_ts_diagram":
        args = data
    elif fixture_name == "cycles":
        args = (data[0],)
    else:
        args = (data,)
    render = getattr(figures, figure_name)
    english = render(*args, language="en")
    chinese = render(*args, language="zh")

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
            for coordinate in ("x", "y", "z"):
                english_values = getattr(english_trace, coordinate, None)
                chinese_values = getattr(chinese_trace, coordinate, None)
                if english_values is not None:
                    np.testing.assert_array_equal(
                        english_values, chinese_values
                    )


def test_ts_chinese_labels_and_markers_preserve_actual_ideal_paths() -> None:
    figures = importlib.import_module("gas_turbine_cycle.figures")
    actual = _paths_frame("actual")
    ideal = _paths_frame("ideal", entropy_offset=-0.03)
    interactive = figures.plotly_ts_diagram(actual, ideal, language="zh")
    paper = figures.matplotlib_ts_diagram(actual, ideal, language="zh")

    assert [trace.name for trace in interactive.data] == ["实际", "理想"]
    assert interactive.data[0].marker.symbol == "circle"
    assert interactive.data[1].marker.symbol == "square"
    assert "过程" in interactive.data[0].hovertemplate
    assert paper.axes[0].lines[0].get_label() == "实际"
    assert paper.axes[0].lines[1].get_label() == "理想"
