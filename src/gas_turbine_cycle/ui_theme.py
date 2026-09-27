"""Shared, offline presentation for the three Streamlit model views."""

import streamlit as st

# Use stable widget/test IDs, not generated Emotion class names. Native inputs,
# keyboard focus and Streamlit's status/error components remain functional.
DASHBOARD_CSS = """
<style>
:root {
    --engine-blue: #0071e3;
    --engine-ink: #1d1d1f;
    --engine-muted: #60646c;
    --engine-line: #e5e7eb;
    --engine-font: -apple-system, BlinkMacSystemFont, "SF Pro Text",
        "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
}
.stApp {
    background: #f5f5f7;
    color: var(--engine-ink);
    font-family: var(--engine-font);
}
[data-testid="stAppViewContainer"] .main,
[data-testid="stMain"] { background: #f5f5f7; }
[data-testid="stHeader"] {
    background: rgba(245, 245, 247, 0.88);
    backdrop-filter: blur(18px);
}
[data-testid="stAppDeployButton"] { display: none; }
.block-container {
    max-width: 1480px;
    padding: 3.3rem 3rem 4rem;
}
h1, h2, h3, h4, p, label, input, textarea, button {
    font-family: var(--engine-font);
}
h1 {
    font-size: clamp(1.9rem, 2.7vw, 2.75rem) !important;
    font-weight: 650 !important;
    letter-spacing: -0.045em;
    line-height: 1.2 !important;
    padding-bottom: 0.6rem !important;
}
h2 {
    font-size: 1.4rem !important;
    font-weight: 620 !important;
    letter-spacing: -0.025em;
}
h3 { font-size: 1.1rem !important; font-weight: 600 !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: var(--engine-muted);
    font-size: 0.84rem;
    line-height: 1.65;
}
[data-testid="stSidebar"] {
    background: #eeeeF2;
    border-right: 1px solid #e0e1e6;
}
[data-testid="stSidebarContent"] { padding-top: 0.75rem; }
[data-testid="stSidebar"] h2 { font-size: 1.12rem !important; }
[data-testid="stSidebar"] hr {
    margin: 1.15rem 0;
    border-color: #dbdde3;
}
.st-key-model_mode [role="radiogroup"],
.st-key-aet_chapter [role="radiogroup"] { gap: 0.3rem; }
.st-key-model_mode label,
.st-key-aet_chapter label {
    width: 100%;
    box-sizing: border-box;
    padding: 0.62rem 0.7rem;
    border: 1px solid transparent;
    border-radius: 11px;
    margin: 0;
    min-height: 42px;
    transition: background 140ms ease, box-shadow 140ms ease;
}
.st-key-model_mode label:hover,
.st-key-aet_chapter label:hover { background: #e4e5eb; }
.st-key-model_mode label:has(input:checked),
.st-key-aet_chapter label:has(input:checked) {
    background: #fff;
    border-color: #e0e3ea;
    box-shadow: 0 2px 6px rgba(29, 29, 31, 0.05);
}
.st-key-model_mode label:has(input:checked) p,
.st-key-aet_chapter label:has(input:checked) p {
    color: #0064c8;
    font-weight: 600;
}
[data-testid="stMetric"] {
    background: #fff;
    border: 1px solid var(--engine-line);
    border-radius: 18px;
    padding: 1.05rem 1.05rem 0.95rem;
    min-height: 112px;
    box-shadow: 0 3px 14px rgba(29, 29, 31, 0.025);
}
[data-testid="stMetricLabel"] {
    color: #5c616b;
    font-size: 0.8rem;
}
[data-testid="stMetricLabel"] p { white-space: normal; }
[data-testid="stMetricValue"] {
    color: #1d1d1f;
    font-size: clamp(1.25rem, 1.65vw, 1.9rem);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.035em;
    line-height: 1.35;
}
[data-testid="stMetricValue"] > div {
    white-space: normal;
    overflow: visible;
    text-overflow: clip;
    overflow-wrap: anywhere;
}
[data-testid="stMetricValue"] p,
[data-testid="stMetricDelta"] p {
    white-space: normal;
    overflow: visible;
    text-overflow: clip;
    overflow-wrap: anywhere;
}
/* Only metric rows wrap; input forms and chart columns keep their layouts. */
[data-testid="stHorizontalBlock"]:has(
    > [data-testid="stColumn"] [data-testid="stMetric"]
) { flex-wrap: wrap; }
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:has(
    [data-testid="stMetric"]
) {
    flex: 1 1 150px !important;
    min-width: 150px !important;
}
[data-testid="stMetricDelta"] { font-size: 0.75rem; }
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.35rem;
    background: #e9e9ee;
    border-radius: 13px;
    padding: 0.3rem;
    margin: 0.5rem 0 1.15rem;
    overflow-x: auto;
    scrollbar-width: thin;
}
[data-testid="stTabs"] [role="tab"] {
    border-radius: 9px;
    height: 38px;
    padding: 0 0.85rem;
    white-space: nowrap;
    color: #515661;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: #fff;
    color: var(--engine-blue);
    box-shadow: 0 1px 5px rgba(29, 29, 31, 0.09);
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }
[data-testid="stPlotlyChart"] {
    background: #fff;
    border-radius: 18px;
    padding: 0.5rem;
    border: 1px solid var(--engine-line);
    overflow: hidden;
}
[data-testid="stForm"], [data-testid="stExpander"] {
    background: #fff;
    border: 1px solid var(--engine-line);
    border-radius: 15px;
}
[data-testid="stSidebar"] [data-testid="stForm"] {
    background: transparent;
    border: 0;
}
[data-testid="stExpander"] summary { min-height: 46px; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border-radius: 13px;
    overflow: hidden;
}
[data-testid="stNumberInputContainer"],
[data-baseweb="select"] > div, [data-baseweb="input"] {
    background: #fff;
    border-radius: 10px;
    border-color: #d6d9df;
}
[data-testid="stButton"] > button,
[data-testid="stFormSubmitButton"] > button,
[data-testid="stDownloadButton"] > button {
    border-radius: 11px;
    min-height: 40px;
    font-weight: 500;
    border-color: #d6d9df;
    transition: background 140ms ease, border-color 140ms ease;
}
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--engine-blue);
    border-color: var(--engine-blue) !important;
    color: #fff;
}
button:focus-visible, input:focus-visible,
[role="tab"]:focus-visible, label:has(input:focus-visible) {
    outline: 3px solid #83baff !important;
    outline-offset: 3px;
}
.model-badge {
    background: #e3edf9;
    border: 1px solid #cfdef2;
    border-radius: 13px;
    padding: 0.8rem 0.9rem;
    margin: 0.35rem 0 1rem;
    color: #254664;
    font-size: 0.85rem;
    line-height: 1.6;
}
.small-note { color: #60646c; font-size: 0.85rem; }
@media (max-width: 1100px) {
    .block-container { padding-left: 1.6rem; padding-right: 1.6rem; }
    [data-testid="stMetric"] { padding: 0.8rem; }
}
@media (max-width: 700px) {
    .block-container { padding: 2.2rem 1rem 3rem; }
    h1 { font-size: 1.8rem !important; }
    [data-testid="stMetricValue"] { font-size: 1.6rem; }
    [data-testid="stTabs"] [role="tab"] { padding: 0 0.65rem; }
}
@media (prefers-reduced-motion: reduce) {
    .st-key-model_mode label, .st-key-aet_chapter label,
    [data-testid="stButton"] > button,
    [data-testid="stFormSubmitButton"] > button,
    [data-testid="stDownloadButton"] > button { transition: none; }
}
</style>
"""


def apply_dashboard_style() -> None:
    """Apply local-only presentation; never change model or session inputs."""
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)
