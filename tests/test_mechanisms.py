from pathlib import Path

import pytest

from gas_turbine_cycle.mechanisms import MechanismMissingError, resolve_mechanism


def test_environment_pins_cantera_32() -> None:
    text = Path("environment.yml").read_text(encoding="utf-8")
    assert "cantera=3.2.*" in text


def test_missing_hychem_reports_exact_repair_command(tmp_path: Path) -> None:
    with pytest.raises(MechanismMissingError) as caught:
        resolve_mechanism("hychem-a2-nox", project_root=tmp_path)
    assert (
        "conda run -n gas-turbine-cycle python scripts/install_hychem.py"
        in str(caught.value)
    )


def test_fallback_disables_nox() -> None:
    spec = resolve_mechanism("ndodecane-reitz")
    assert spec.phase_name == "nDodecane_IG"
    assert spec.supports_nox is False
    assert spec.expected_species == 100
