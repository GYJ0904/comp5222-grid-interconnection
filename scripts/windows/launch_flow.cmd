@echo off
setlocal
cd /d "%~dp0..\.."
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" -u datacenter_interconnection\workflows\run_delta.py --source results\base\ieee118 --flow-reference results\path_delta\predictions --out results\path_flow %*
exit /b %ERRORLEVEL%
