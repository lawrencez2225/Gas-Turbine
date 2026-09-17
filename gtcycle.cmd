@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
set "MPLBACKEND=Agg"
conda run --no-capture-output -n gas-turbine-cycle python -m gas_turbine_cycle.cli %*
exit /b %ERRORLEVEL%
