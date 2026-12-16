@echo off
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_experiment.ps1" %*
if errorlevel 1 (
    echo Startup failed. Check the message above.
    pause
    exit /b 1
)
