@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Mahjong AI Workbench

set "VENV_PY=.venv\Scripts\python.exe"
set "APP_PORT=8501"
set "NO_BROWSER=0"
if /I "%~1"=="--no-browser" set "NO_BROWSER=1"

set "PYTHONUTF8=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"

rem ---------------------------------------------------------------
rem 1. Make sure the local virtual environment exists
rem ---------------------------------------------------------------
if exist "%VENV_PY%" goto check_deps

echo [Mahjong AI] .venv not found. Creating virtual environment...
where py >nul 2>nul
if errorlevel 1 goto venv_python
py -3.12 -m venv .venv >nul 2>nul
if exist "%VENV_PY%" goto check_deps
py -3 -m venv .venv >nul 2>nul
if exist "%VENV_PY%" goto check_deps
goto venv_python

:venv_python
python -m venv .venv >nul 2>nul
if not exist "%VENV_PY%" goto venv_fail
goto check_deps

:venv_fail
echo [ERROR] Could not create .venv. Please install Python 3.11 or 3.12 first.
echo         Download: https://www.python.org/downloads/
pause
exit /b 1

rem ---------------------------------------------------------------
rem 2. Make sure dependencies are installed
rem ---------------------------------------------------------------
:check_deps
"%VENV_PY%" -c "import streamlit, cv2, pandas, numpy" >nul 2>nul
if not errorlevel 1 goto deps_ok

echo [Mahjong AI] Installing dependencies. First run may take several minutes...
"%VENV_PY%" -m pip install --upgrade pip
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto deps_fail

:deps_ok
if "%NO_BROWSER%"=="1" goto run_headless

rem ---------------------------------------------------------------
rem 3. If the workbench is already running, just open the browser
rem ---------------------------------------------------------------
"%VENV_PY%" -c "import urllib.request,sys; d=urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=1).read(); sys.exit(0 if d.strip()==b'ok' else 1)" >nul 2>nul
if not errorlevel 1 goto already_running
goto run_browser

:already_running
echo [Mahjong AI] Workbench is already running. Opening browser...
start "" "http://localhost:%APP_PORT%/"
exit /b 0

rem ---------------------------------------------------------------
rem 4. Start Streamlit (browser opens automatically)
rem ---------------------------------------------------------------
:run_browser
echo [Mahjong AI] Starting workbench at http://localhost:%APP_PORT%/
echo Keep this window open while using the app. Press Ctrl+C to stop.
echo.
"%VENV_PY%" -m streamlit run app.py --server.port %APP_PORT% --browser.gatherUsageStats false --server.fileWatcherType none
goto after_run

:run_headless
echo [Mahjong AI] Starting workbench at http://localhost:%APP_PORT%/ (no browser)
"%VENV_PY%" -m streamlit run app.py --server.port %APP_PORT% --server.headless true --browser.gatherUsageStats false --server.fileWatcherType none
goto after_run

:after_run
if errorlevel 1 goto run_fail
endlocal
exit /b 0

:run_fail
echo.
echo [ERROR] The workbench exited with an error. See the messages above.
pause
exit /b 1

:deps_fail
echo.
echo [ERROR] Dependency installation failed. Please check your network and retry.
pause
exit /b 1
