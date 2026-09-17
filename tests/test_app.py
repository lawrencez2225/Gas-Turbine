"""Streamlit application smoke test."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_renders_five_scientific_workspaces() -> None:
    app_path = Path(__file__).parents[1] / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=45).run()

    assert not app.exception
    assert app.sidebar.radio(key="model_mode").options == [
        "变物性循环分析",
        "航空发动机简化模型",
        "航空发动机完整模型",
    ]
    assert (
        "\u53d8\u6bd4\u70ed\u822a\u7a7a\u71c3\u6c14\u8f6e\u673a\u5faa\u73af"
        in app.title[0].value
    )
    assert [tab.label for tab in app.tabs] == [
        "\u5faa\u73af\u603b\u89c8",
        "\u538b\u6bd4\u626b\u63cf",
        "\u6027\u80fd\u5730\u56fe",
        "\u80fd\u91cf\u5206\u6790",
        "\u8bba\u6587\u56fe\u5bfc\u51fa",
    ]
    assert len(app.metric) >= 5
