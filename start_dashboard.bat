@echo off
REM Solar Farm Mission Control - Windows Startup Script
cd /d "%~dp0"
if not exist "%TEMP%\matplotlib_solar" mkdir "%TEMP%\matplotlib_solar" >nul 2>&1
set "MPLCONFIGDIR=%TEMP%\matplotlib_solar"
if exist "C:\Users\ASUS\AppData\Local\Python\bin\python.exe" (
    "C:\Users\ASUS\AppData\Local\Python\bin\python.exe" -m streamlit run dashboard\dashboard.py --server.port 8501
) else (
    python -m streamlit run dashboard\dashboard.py --server.port 8501
)
