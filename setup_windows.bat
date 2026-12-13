@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
for %%V in (3.13 3.12 3.11 3.10) do (
  py -%%V -c "import sys" >nul 2>&1
  if not errorlevel 1 (
    py -%%V scripts\setup.py %*
    goto done
  )
)
python scripts\setup.py %*
:done
if errorlevel 1 (
  echo Setup failed. Install 64-bit Python 3.10 through 3.13 and try again.
  pause
  exit /b 1
)
pause
exit /b 0
