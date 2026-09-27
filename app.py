"""Unified offline entry point for three complementary engine models."""

from __future__ import annotations

import os

import streamlit as st

from gas_turbine_cycle.ui_theme import apply_dashboard_style

MODEL_LABELS = (
    "变物性循环分析",
    "航空发动机简化模型",
    "航空发动机完整模型",
)
MODEL_KEYS = ("cycle", "simple", "full")

st.set_page_config(
    page_title="航空发动机循环分析",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_dashboard_style()
default_model = os.environ.get("GTCYCLE_MODEL", "cycle")
default_index = (
    MODEL_KEYS.index(default_model) if default_model in MODEL_KEYS else 0
)
selected_model = st.sidebar.radio(
    "分析模型", MODEL_LABELS, index=default_index, key="model_mode"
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
