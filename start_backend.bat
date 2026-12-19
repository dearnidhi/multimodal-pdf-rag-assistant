@echo off
setlocal
set ROOT=%~dp0
cd /d "%ROOT%backend"

if not exist "%ROOT%venv\Scripts\activate.bat" (
    echo [setup] Creating Python virtual environment...
    python -m venv "%ROOT%venv"
)

call "%ROOT%venv\Scripts\activate.bat"

echo [setup] Installing/verifying backend dependencies...
pip install -r requirements.txt

if not exist "%ROOT%backend\.env" (
    echo.
    echo [setup] No backend\.env found - run setup.bat first to create one
    echo         and add your free API keys ^(Groq, Cohere, OpenRouter, HF^).
    echo.
    pause
    exit /b 1
)

echo.
echo ============================================
echo  Backend starting at http://localhost:8000
echo  Keep this window open. Press Ctrl+C to stop.
echo ============================================
echo.
python app.py

pause
