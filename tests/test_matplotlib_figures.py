"""Tests for publication-quality Matplotlib figures."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from gas_turbine_cycle.analysis import performance_map, pressure_ratio_sweep
from gas_turbine_cycle.cycle import solve_cycle
from gas_turbine_cycle.figures import (
    matplotlib_energy_balance,
    matplotlib_heatmaps,
    matplotlib_sweep,
    matplotlib_ts_diagram,
)
from gas_turbine_cycle.models import CycleInputs
from gas_turbine_cycle.paths import process_paths


def test_matplotlib_publication_figure_family_uses_solved_data() -> None:
    inputs = CycleInputs()
    actual = solve_cycle(inputs)
    ideal = solve_cycle(inputs, ideal=True)
    actual_paths = process_paths(actual, points=12)
    ideal_paths = process_paths(ideal, points=12)
    sweep = pressure_ratio_sweep(
        inputs,
        pressure_ratios=np.array([2.0, 10.0, 60.0]),
    )
    map_data = performance_map(
        inputs,
        pressure_ratios=np.array([2.0, 10.0, 60.0]),
        turbine_inlet_temperatures_k=np.array([1000.0, 1400.0, 1800.0]),
    )

    figures = (
        matplotlib_ts_diagram(actual_paths, ideal_paths),
        matplotlib_sweep(sweep),
        matplotlib_heatmaps(map_data),
        matplotlib_energy_balance(actual),
    )

    try:
        assert all(isinstance(figure, Figure) for figure in figures)
        assert all(
            figure.get_layout_engine() is not None for figure in figures
        )
        assert len(figures[0].axes) == 1
        assert len(figures[1].axes) == 2
        assert len(figures[2].axes) >= 2
        assert len(figures[3].axes) == 1
    finally:
        for figure in figures:
            plt.close(figure)
