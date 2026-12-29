@echo off
rem Prepares static data, prints the Textport line, then runs only the tracker. Press Ctrl+C to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first.
  exit /b 1
)
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
".venv\Scripts\python.exe" -m mirror.td_export || exit /b 1
".venv\Scripts\python.exe" -m mirror.tracker %*
