@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo First run: setting up the transcriber environment. This downloads a few GB and takes a while...
    "C:\Program Files\Python311\python.exe" -m venv .venv || goto :failed
    ".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :failed
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :failed
)

start "" ".venv\Scripts\pythonw.exe" "%~dp0app.py"
exit /b 0

:failed
echo.
echo Setup failed. Delete the .venv folder and run this file again.
pause
exit /b 1
