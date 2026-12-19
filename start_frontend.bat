@echo off
setlocal
set ROOT=%~dp0
cd /d "%ROOT%frontend"

if not exist "node_modules" (
    echo [setup] Installing frontend dependencies...
    call npm install
)

echo.
echo ============================================
echo  Frontend starting at http://localhost:5173
echo  Keep this window open. Press Ctrl+C to stop.
echo ============================================
echo.
call npm run dev

pause
