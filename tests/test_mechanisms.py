from pathlib import Path

import pytest

import gas_turbine_cycle.mechanisms as mechanisms
from gas_turbine_cycle.mechanisms import (
    MechanismMissingError,
    resolve_mechanism,
)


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


def test_mechanism_metadata_captures_provenance_and_scientific_limits() -> (
    None
):
    hychem = mechanisms.mechanism_metadata_payload("hychem-a2-nox")
    assert hychem["display_name"] == "Stanford HyChem A2 / POSF10325"
    assert hychem["chemistry_scope"] == "high-temperature gas-phase chemistry"
    assert hychem["chemistry_model"] == "HyChem v2 plus Glarborg NOx chemistry"
    assert (hychem["species_count"], hychem["cantera_reaction_objects"]) == (
        71,
        538,
    )
    assert hychem["includes_ntc_low_temperature_chemistry"] is False
    assert (
        hychem["official_source_url"]
        == "https://web.stanford.edu/group/haiwanglab/HyChem/"
        "pages/download_cantera.html"
    )
    assert (
        hychem["citation"]
        == "C. Saggese et al., A physics-based approach to modeling real-fuel "
        "combustion chemistry - V. NOx formation from a typical Jet A, "
        "Combustion and Flame 212 (2020) 270-278."
    )
    assert (
        hychem["scientific_limits"]["model_output"]
        == "homogeneous-reactor, mechanism-level trend"
    )
    assert hychem["scientific_limits"]["certification_emissions"] is False
    assert hychem["scientific_limits"]["excluded_physics"] == [
        "spray/atomization",
        "droplet evaporation",
        "spatial mixing",
        "combustor/flame-tube flow field",
        "wall heat transfer",
    ]

    fallback = mechanisms.mechanism_metadata_payload("ndodecane-reitz")
    assert fallback["display_name"] == "nDodecane-Reitz"
    assert fallback["supports_nox"] is False
    assert fallback["is_jet_a_hychem"] is False
