@echo off
setlocal
set "PYTHONPATH=%~dp0src"
set "MPLBACKEND=Agg"
set "GTCYCLE_MODEL=full"

cd /d "%~dp0"
if errorlevel 1 (
    echo [ERROR] Cannot open the project directory.
    echo Move the project to an accessible folder and try again.
    pause
    exit /b 1
)

where conda >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Conda was not found.
    echo Install Anaconda or Miniconda, then run this script from Anaconda Prompt.
    pause
    exit /b 1
)

if not exist "app.py" (
    echo [ERROR] app.py was not found in:
    echo %CD%
    echo Keep this script in the project root directory.
    pause
    exit /b 1
)

echo Starting the gas-turbine-cycle dashboard...
echo Close this window or press Ctrl+C to stop the server.
echo.

conda run --no-capture-output -n gas-turbine-cycle python -m streamlit run app.py --server.headless false
set "EXIT_CODE=%ERRORLEVEL%"

if "%EXIT_CODE%"=="0" goto :success
echo.
echo [ERROR] The dashboard stopped with exit code %EXIT_CODE%.
echo Ensure the environment exists by running:
echo     conda env create -f environment.yml
pause
exit /b %EXIT_CODE%

:success
endlocal
exit /b 0
