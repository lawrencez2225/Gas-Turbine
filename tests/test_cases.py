import json
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import pytest

from gas_turbine_cycle.cases import (
    ResearchCase,
    StudySettings,
    bundle_bytes,
    case_bytes,
    parse_case,
)
from gas_turbine_cycle.turbofan_models import TurbofanInputs


def sample():
    return ResearchCase(
        "巡航对照",
        TurbofanInputs(flight_mach=0.8),
        "ndodecane-reitz",
        StudySettings("altitude_mach", 21, 0.9, 3.0),
    )


def test_case_roundtrip_retains_every_field():
    case = sample()
    restored, record = parse_case(case_bytes(case, {"test": True}))
    assert restored == case
    assert record == {"test": True}


@pytest.mark.parametrize(
    "field,value",
    [
        ("flight_mach", float("nan")),
        ("bypass_ratio", True),
        ("overall_pressure_ratio", 61),
        ("fan_pressure_ratio", 0),
        ("ambient_mode", "bad"),
    ],
)
def test_reject_invalid_inputs(field, value):
    data = json.loads(case_bytes(sample(), {}))
    data["inputs"][field] = value
    with pytest.raises(ValueError):
        parse_case(json.dumps(data))


def test_reject_unknown_schema_and_oversize():
    data = json.loads(case_bytes(sample(), {}))
    data["schema_version"] = 2
    with pytest.raises(ValueError):
        parse_case(json.dumps(data))
    with pytest.raises(ValueError):
        parse_case(b" " * 256001)


def test_bundle_contains_portable_case_and_tables():
    raw = case_bytes(sample(), {})
    with ZipFile(
        BytesIO(bundle_bytes(raw, {"metrics.csv": b"x,y\n1,2"}))
    ) as archive:
        assert sorted(archive.namelist()) == ["case.json", "metrics.csv"]
        assert parse_case(archive.read("case.json"))[0] == sample()
    with pytest.raises(ValueError):
        bundle_bytes(raw, {"../outside": b""})


def test_apply_case_restores_widgets_and_invalidates_previous_results():
    from gas_turbine_cycle.research_ui import apply_case_to_state

    state = {"tf_map_result": "stale", "tf_finite_rate_signature": "stale"}
    case = replace(
        sample(),
        inputs=replace(
            sample().inputs,
            ambient_mode="manual",
            manual_ambient_pressure_pa=40000.0,
            fuel_temperature_k=320.0,
        ),
    )
    apply_case_to_state(case, state)
    assert state["tf_flight_mach"] == 0.8
    assert state["tf_manual_pressure_kpa"] == 40.0
    assert state["tf_ambient_mode"] == "手动"
    assert state["tf_case_hidden_inputs"].fuel_temperature_k == 320.0
    assert state["tf_map_resolution"] == 21
    assert (
        "tf_map_result" not in state
        and "tf_finite_rate_signature" not in state
    )
