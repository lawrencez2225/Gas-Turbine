import importlib
import importlib.util


def _load_module(name: str):
    spec = importlib.util.find_spec(name)
    assert spec is not None, f"missing module: {name}"
    return importlib.import_module(name)


def test_variable_heat_capacity_uses_coolprop() -> None:
    models = _load_module("gas_turbine_cycle.models")
    thermo = _load_module("gas_turbine_cycle.thermodynamics")

    air = thermo.AirProperties()
    cold = air.state_tp("cold", temperature_k=300.0, pressure_pa=101_325.0)
    hot = air.state_tp("hot", temperature_k=1600.0, pressure_pa=101_325.0)

    assert isinstance(cold, models.StatePoint)
    assert hot.cp_j_per_kg_k > cold.cp_j_per_kg_k + 50.0
    assert hot.gamma < cold.gamma
