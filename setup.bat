@echo off
setlocal
set ROOT=%~dp0

echo ============================================
echo  Plant Document Assistant - First-time Setup
echo ============================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found on this system.
    echo         Install Python 3.10+ from https://www.python.org/downloads/
    echo         and check "Add python.exe to PATH" during install, then run this again.
    pause
    exit /b 1
)

where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js was not found on this system.
    echo         Install Node.js 18+ from https://nodejs.org/ then run this again.
    pause
    exit /b 1
)

echo [1/3] Setting up Python virtual environment and backend dependencies...
if not exist "%ROOT%venv\Scripts\activate.bat" (
    python -m venv "%ROOT%venv"
)
call "%ROOT%venv\Scripts\activate.bat"
pip install -r "%ROOT%backend\requirements.txt"

echo.
echo [2/3] Setting up frontend dependencies...
cd /d "%ROOT%frontend"
call npm install
cd /d "%ROOT%"

echo.
echo [3/3] Setting up API keys...
if not exist "%ROOT%backend\.env" (
    copy "%ROOT%backend\.env.example" "%ROOT%backend\.env" >nul
    echo.
    echo A new backend\.env file was created from the template.
    echo This project runs on FREE-tier API keys only - you need your own
    echo  ^(each person needs their own free account, do not reuse someone else's^):
    echo    Groq          https://console.groq.com/keys
    echo    Cohere        https://dashboard.cohere.com/api-keys
    echo    OpenRouter    https://openrouter.ai/keys
    echo    Hugging Face  https://huggingface.co/settings/tokens
    echo.
    echo Notepad will now open backend\.env - paste your keys in, save, and close it.
    echo.
    pause
    notepad "%ROOT%backend\.env"
) else (
    echo backend\.env already exists, leaving it as is.
)

echo.
echo ============================================
echo  Setup complete. Run start_app.bat to launch the project.
echo ============================================
echo.
pause
