@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" -u run_edge_seeds.py --source ..\..\results\ieee118 --flow-run ..\..\path_flow_118\results --graphgps-run ..\..\path_edge_seeds_118\results --out ..\results >> ..\results\runner.log 2>&1
exit /b %ERRORLEVEL%
