"""Documentation and source-boundary checks for offline operation."""

from pathlib import Path


def test_docs_use_the_existing_environment() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")

    assert (
        "conda env update --name gas-turbine-cycle --file environment.yml"
        in readme
    )
    assert (
        "conda run -n gas-turbine-cycle python scripts/install_hychem.py"
        in readme
    )
    assert (
        "conda run -n gas-turbine-cycle python scripts/install_hychem.py "
        "--verify-only"
        in readme
    )
    assert "gtcycle" in readme


def test_docs_state_the_offline_scientific_contract() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")

    for statement in (
        "Cantera 是现有 Conda 环境中的 Python 库",
        "HyChem 只由显式安装脚本联网下载",
        "HyChem 机理文件不随本项目分发",
        "运行期完全离线",
        "A2NOx 是高温气相机理",
        "机理级趋势，不是认证排放结果",
        "回退机理不提供 NOx",
        "PNG 固定为 600 dpi",
    ):
        assert statement in readme


def test_runtime_contains_no_download_calls() -> None:
    package = Path("src/gas_turbine_cycle")
    runtime_files = (
        "combustion.py",
        "turbofan.py",
        "turbofan_analysis.py",
        "turbofan_ui.py",
        "turbofan_dashboard.py",
    )

    for name in runtime_files:
        source = (package / name).read_text(encoding="utf-8")
        assert "urlopen(" not in source
        assert "requests.get(" not in source
        assert "httpx.get(" not in source
