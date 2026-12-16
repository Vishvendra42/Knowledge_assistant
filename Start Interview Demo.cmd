@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto run
echo Preparing Python 3.11 for the first run...
where uv >nul 2>nul
if errorlevel 1 (
    py -3.11 -m venv .venv
    if errorlevel 1 goto failed
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
) else (
    uv venv --python 3.11 .venv
    if errorlevel 1 goto failed
    uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
)
if errorlevel 1 goto failed
:run
".venv\Scripts\python.exe" scripts\start_demo.py %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Demo startup failed. See the message above and logs in .venv\demo-logs.
if "%~1"=="" pause
exit /b 1
