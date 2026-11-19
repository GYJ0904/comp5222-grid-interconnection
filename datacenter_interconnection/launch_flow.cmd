@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" -u run_delta.py --source ..\..\results\ieee118 --flow-reference ..\..\path_delta_118\results\predictions --out ..\results >> ..\results\runner.log 2>&1
exit /b %ERRORLEVEL%
