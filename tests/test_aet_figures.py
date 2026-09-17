"""Both chart systems plot the same numbers without bridging invalid points."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from gas_turbine_cycle.aet_figures import interactive_lines, paper_lines
from gas_turbine_cycle.exports import figure_bytes


def test_chart_data_and_missingness_match_across_renderers():
    frame = pd.DataFrame(
        {
            "Pressure ratio [-]": [2, 10, 20, 60],
            "Efficiency [%]": [10, 30, np.nan, 40],
        }
    )
    args = (
        frame,
        "Pressure ratio [-]",
        ["Efficiency [%]"],
        "Cycle efficiency",
        "Efficiency [%]",
        "AET L4; test case",
    )
    interactive, paper = interactive_lines(*args), paper_lines(*args)
    np.testing.assert_allclose(
        interactive.data[0].y,
        paper.axes[0].lines[0].get_ydata(),
        equal_nan=True,
    )
    assert not interactive.data[0].connectgaps
    assert paper.axes[0].get_ylabel() == interactive.layout.yaxis.title.text
    with Image.open(BytesIO(figure_bytes(paper, "png"))) as image:
        assert image.info["dpi"][0] == pytest.approx(600, abs=1)
    plt.close(paper)


def test_invalid_endpoint_does_not_hide_requested_scan_domain():
    frame = pd.DataFrame(
        {"BPR [-]": [0, 6, 20], "Thrust [kN]": [13, 20, np.nan]}
    )
    args = (frame, "BPR [-]", ["Thrust [kN]"], "Thrust", "Thrust [kN]")
    interactive, paper = interactive_lines(*args), paper_lines(*args)
    assert tuple(interactive.layout.xaxis.range) == (0, 20)
    assert paper.axes[0].get_xlim() == pytest.approx((0, 20))
    assert np.isnan(interactive.data[0].y[-1])
    assert np.isnan(paper.axes[0].lines[0].get_ydata()[-1])
    plt.close(paper)
