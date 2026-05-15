@echo off
cd /d "%~dp0"
echo Starting AI Fraud Detection...
echo.

if not exist ".venv\Scripts\python.exe" (
    echo Could not find .venv\Scripts\python.exe
    echo Please make sure the virtual environment exists in this folder.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none

echo.
echo Streamlit stopped. If you saw an error above, fix it and run this file again.
pause
