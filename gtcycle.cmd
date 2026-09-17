@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 exit /b 1
set "PYTHONPATH=%~dp0src"
set "MPLBACKEND=Agg"
conda run --no-capture-output -n gas-turbine-cycle python -m gas_turbine_cycle.cli %*
exit /b %ERRORLEVEL%
