from gas_turbine_cycle.verification import (
    analytic_reference,
    benchmark_cases,
    run_benchmarks,
)


def test_three_independent_cycle_benchmarks_pass():
    frame = run_benchmarks()
    assert frame["case"].nunique() == 3
    assert len(frame) == 75
    assert frame["passed"].all(), frame.loc[~frame["passed"]].to_string()


def test_benchmarks_cover_both_nozzle_regimes():
    refs = [analytic_reference(case) for case in benchmark_cases().values()]
    assert {r["bypass_choked"] for r in refs} == {0.0, 1.0}
    assert all(r["net_thrust_N"] > 0 for r in refs)
