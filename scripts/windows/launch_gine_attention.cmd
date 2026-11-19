@echo off
setlocal
cd /d "%~dp0..\.."
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" -u datacenter_interconnection\workflows\run_edge_seeds.py --source results\base\ieee118 --flow-run results\path_flow --graphgps-run results\edge_seeds --out results\gine_attention --training-slots 1 %*
exit /b %ERRORLEVEL%
