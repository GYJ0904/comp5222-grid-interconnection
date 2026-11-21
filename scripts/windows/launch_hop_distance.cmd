@echo off
setlocal
cd /d "%~dp0..\.."
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "MPLBACKEND=Agg"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" -u datacenter_interconnection\evaluation\report_hop_distance.py --reference results\path_flow\predictions --data results\base\ieee118\data.npz --runs results\edge_seeds --runs results\gine_attention --audit results\base\ieee118\data.audit.json --out results\hop_distance --gains %*
exit /b %ERRORLEVEL%