@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Mahjong AI Workbench - CPU Fast (Port 8502)

set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Missing .venv python. Please run start_workbench.bat once to create .venv first.
    pause
    exit /b 1
)

rem Starts a FRESH Streamlit process on port 8502 (new code, CPU fast preset selected by default).
rem Never kills or reuses an older Streamlit instance on port 8501.
echo Starting fresh workbench at http://localhost:8502/ ...
echo In the Realtime tab, default preset is [CPU Fast Preset], default start is 60s.
echo Keep this window open while using the app. Press Ctrl+C to stop.
echo.

"%VENV_PY%" -m streamlit run app.py --server.port 8502 --browser.gatherUsageStats false --server.fileWatcherType none
if errorlevel 1 pause
endlocal
