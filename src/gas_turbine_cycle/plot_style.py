"""Shared visual tokens; no global Plotly templates or Matplotlib mutation."""

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.text import Text

BLUE = "#0071E3"
ORANGE = "#B66A18"
TEAL = "#087F8C"
PURPLE = "#8657A6"
NEUTRAL = "#86868B"
INK = "#1D1D1F"
GRID = "#E8E8ED"
PLOTLY_FONT = "-apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif"

# Light-to-dark sequential scales preserve ordering without rainbow hue bands.
BLUE_SCALE = (
    (0.0, "#F1F6FC"),
    (0.25, "#BBD5F4"),
    (0.5, "#73AAE5"),
    (0.75, "#287CC6"),
    (1.0, "#174976"),
)
TEAL_SCALE = (
    (0.0, "#EFF8F8"),
    (0.25, "#B9DEDF"),
    (0.5, "#6BB7BD"),
    (0.75, "#268C96"),
    (1.0, "#105A63"),
)
AMBER_SCALE = (
    (0.0, "#FCF7EF"),
    (0.25, "#EBD8B7"),
    (0.5, "#D4B278"),
    (0.75, "#B1833D"),
    (1.0, "#76531D"),
)
PLOTLY_SCALES = {
    "blue": BLUE_SCALE,
    "teal": TEAL_SCALE,
    "amber": AMBER_SCALE,
}
PAPER_SCALES = {
    name: LinearSegmentedColormap.from_list(f"engine_{name}", stops)
    for name, stops in PLOTLY_SCALES.items()
}

_AVAILABLE_FONTS = {font.name for font in fontManager.ttflist}
_CJK_FONTS = (
    "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "SimHei",
)
PAPER_RC = {
    "font.family": "sans-serif",
    # Local CJK fallbacks keep Chinese publication exports readable offline.
    "font.sans-serif": [
        family
        for family in (
            "Arial", *_CJK_FONTS, "Helvetica", "DejaVu Sans",
        )
        if family in _AVAILABLE_FONTS
    ],
    "font.size": 9.0,
    "text.color": INK,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": NEUTRAL,
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 1.0,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def apply_paper_fonts(figure: Figure) -> Figure:
    """Apply offline fallbacks to labels added after an rc_context closes."""
    families = PAPER_RC["font.sans-serif"]
    cjk_families = [family for family in _CJK_FONTS if family in families]
    chinese_first = cjk_families + [
        family for family in families if family not in cjk_families
    ]
    for text in figure.findobj(match=Text):
        # MathText does not use the usual fallback chain for non-math text.
        # Mixed Chinese/formula labels therefore need a local CJK font first.
        has_chinese = any(
            "\u4e00" <= char <= "\u9fff" for char in text.get_text()
        )
        text.set_fontfamily(chinese_first if has_chinese else families)
    return figure
