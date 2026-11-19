@echo off
setlocal
cd /d "%~dp0..\.."
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" -u datacenter_interconnection\workflows\run_main.py --out results\base --device cuda:0 --training-slots 1 %*
exit /b %ERRORLEVEL%
