@echo off
conda run --no-capture-output -n gas-turbine-cycle python -m gas_turbine_cycle.cli %*
