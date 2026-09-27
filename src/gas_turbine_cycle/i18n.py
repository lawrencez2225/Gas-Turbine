"""Small, offline Chinese/English presentation helpers for this dashboard."""

import streamlit as st


def refresh_option_labels() -> None:
    """Resend selected options when their displayed language changes.

    Streamlit serializes radio/selectbox values as formatted strings. The
    stored physical choice is unchanged, but the browser needs the new label
    explicitly; otherwise it can show an empty selection after translation.
    """
    for key in (
        "model_mode", "aet_chapter", "cycle_paper_figure", "j_nozzle",
        "f_nozzle", "tf_preset", "tf_mechanism", "tf_ambient_mode",
        "tf_map_kind", "tf_map_metric", "tf_paper_choice",
    ):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def get_language() -> str:
    """Return the session language without changing any physical inputs."""
    language = st.session_state.get("ui_language", "zh")
    if language not in ("zh", "en"):
        raise ValueError(f"Unsupported UI language: {language!r}")
    return language


def tr(zh: str, en: str, *, language: str | None = None) -> str:
    """Select authored text; no network translation or numerical conversion."""
    selected = get_language() if language is None else language
    if selected not in ("zh", "en"):
        raise ValueError(f"Unsupported UI language: {selected!r}")
    return zh if selected == "zh" else en
