@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m meetingai.main
  exit /b %ERRORLEVEL%
)

where py >nul 2>nul
if %ERRORLEVEL%==0 (
  py -m meetingai.main
  exit /b %ERRORLEVEL%
)

where python >nul 2>nul
if %ERRORLEVEL%==0 (
  python -m meetingai.main
  exit /b %ERRORLEVEL%
)

echo Python not found. Create .venv or install Python and retry.
exit /b 1
