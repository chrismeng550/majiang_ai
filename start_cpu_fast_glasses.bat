@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Mahjong AI - CPU Fast Glasses

set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Missing %VENV_PY%. Please run start_workbench.bat once to create .venv first.
    pause
    exit /b 1
)

set "PRESET=%~1"
if "%PRESET%"=="" set "PRESET=cpu_river_fast_rel"
set "START_T=%~2"
if "%START_T%"=="" set "START_T=60"
set "END_T=%~3"
if "%END_T%"=="" set "END_T=140"

echo Starting Mahjong glasses HUD with preset=%PRESET%, range=%START_T% ~ %END_T% seconds...
echo (Direct LiveServer without Streamlit, saving CPU for recognition; temp learning dir, user data safe.)
echo Close this window or press Ctrl+C to stop the server.
echo.

"%VENV_PY%" -X utf8 scripts\start_cpu_fast_glasses.py --preset %PRESET% --start %START_T% --end %END_T%
if errorlevel 1 pause
endlocal
