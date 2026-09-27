"""Unified offline entry point for three complementary engine models."""

from __future__ import annotations

import os

import streamlit as st

from gas_turbine_cycle.i18n import get_language, refresh_option_labels, tr
from gas_turbine_cycle.ui_theme import apply_dashboard_style

MODEL_LABELS = (
    "变物性循环分析",
    "航空发动机简化模型",
    "航空发动机完整模型",
)
MODEL_KEYS = ("cycle", "simple", "full")
MODEL_LABELS_EN = (
    "Variable-property cycle analysis",
    "Simplified aircraft-engine model",
    "Extended aircraft-engine model",
)

st.set_page_config(
    page_title=tr("航空发动机循环分析", "Aircraft Engine Cycle Analysis"),
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_dashboard_style()
st.sidebar.selectbox(
    "语言 / Language",
    ("zh", "en"),
    format_func=lambda language: "中文" if language == "zh" else "English",
    key="ui_language",
    on_change=refresh_option_labels,
)
default_model = os.environ.get("GTCYCLE_MODEL", "cycle")
default_index = (
    MODEL_KEYS.index(default_model) if default_model in MODEL_KEYS else 0
)
selected_model = st.sidebar.radio(
    tr("分析模型", "Analysis model"),
    MODEL_LABELS,
    index=default_index,
    format_func=lambda label, language=get_language(): tr(
        label, MODEL_LABELS_EN[MODEL_LABELS.index(label)], language=language
    ),
    key="model_mode",
)
st.sidebar.divider()

if selected_model == MODEL_LABELS[0]:
    from gas_turbine_cycle.cycle_app import render_cycle_dashboard

    render_cycle_dashboard()
elif selected_model == MODEL_LABELS[1]:
    from gas_turbine_cycle.aet_app import main

    main()
else:
    from gas_turbine_cycle.turbofan_dashboard import render_turbofan_dashboard

    render_turbofan_dashboard()
