"""Visual tokens preserve evidence and global plotting defaults."""

from io import BytesIO

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from PIL import Image

from gas_turbine_cycle.aet_figures import interactive_lines, paper_lines
from gas_turbine_cycle.exports import figure_bytes
from gas_turbine_cycle.plot_style import (
    BLUE,
    GRID,
    INK,
    ORANGE,
    PAPER_SCALES,
    PLOTLY_FONT,
    PLOTLY_SCALES,
)
from gas_turbine_cycle.turbofan_figures import (
    matplotlib_turbofan_map,
    plotly_turbofan_map,
)
from gas_turbine_cycle.turbofan_models import TurbofanMapData


def test_line_style_preserves_numbers_gaps_and_local_defaults():
    before = dict(mpl.rcParams)
    frame = pd.DataFrame(
        {
            "Pressure ratio [-]": [2, 12, 30, 60],
            "Net work [kJ/kg]": [100, 320, np.nan, 200],
            "Reference [kJ/kg]": [120, 350, 400, 280],
        }
    )
    args = (
        frame,
        frame.columns[0],
        list(frame.columns[1:]),
        "Design-point work",
        "Work [kJ/kg]",
    )
    chart, paper = interactive_lines(*args), paper_lines(*args)
    assert chart.layout.paper_bgcolor == "white"
    assert chart.layout.plot_bgcolor == "white"
    assert chart.layout.font.family == PLOTLY_FONT
    assert chart.layout.font.color == INK
    assert chart.layout.xaxis.gridcolor == GRID
    assert [trace.line.color for trace in chart.data] == [BLUE, ORANGE]
    assert len({trace.line.dash for trace in chart.data}) == 2
    for trace, line in zip(chart.data, paper.axes[0].lines, strict=True):
        np.testing.assert_allclose(trace.y, line.get_ydata(), equal_nan=True)
        assert trace.line.color == line.get_color()
        assert trace.connectgaps is False
    with Image.open(BytesIO(figure_bytes(paper, "png"))) as image:
        assert image.info["dpi"][0] == pytest.approx(600, abs=1)
    plt.close(paper)
    assert dict(mpl.rcParams) == before


@pytest.mark.parametrize("name", ["blue", "teal", "amber"])
def test_sequential_scales_have_monotonic_luminance(name):
    rgb = np.array([to_rgb(color) for _, color in PLOTLY_SCALES[name]])
    linear_rgb = np.where(
        rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
    )
    luminance = linear_rgb @ np.array([0.2126, 0.7152, 0.0722])
    assert np.all(np.diff(luminance) < 0)
    for position, color in PLOTLY_SCALES[name]:
        np.testing.assert_allclose(
            PAPER_SCALES[name](float(position))[:3], to_rgb(color), atol=0.005
        )


def test_heatmap_style_keeps_invalid_points_and_units():
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = TurbofanMapData(
        kind="bpr_fpr",
        x_name="fan_pressure_ratio",
        y_name="bypass_ratio",
        x_values=np.array([1.1, 1.5]),
        y_values=np.array([2.0, 8.0]),
        net_thrust_kn=values,
        specific_thrust_n_per_kg_s=values,
        tsfc_kg_per_kn_h=values,
        valid_mask=np.array([[True, False], [True, True]]),
        issue_counts=(),
    )
    chart = plotly_turbofan_map(result)
    paper = matplotlib_turbofan_map(result)
    assert chart.data[0].colorscale == PLOTLY_SCALES["blue"]
    assert np.isnan(chart.data[0].z[0, 1])
    assert chart.data[0].colorbar.title.text == "kN"
    assert np.ma.getmaskarray(paper.axes[0].collections[0].get_array()).any()
    assert paper.axes[0].collections[0].cmap.name == "engine_blue"
    plt.close(paper)
