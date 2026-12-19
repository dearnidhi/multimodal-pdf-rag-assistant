@echo off
setlocal
set ROOT=%~dp0

echo Starting backend and frontend in separate windows...
start "Backend  (localhost:8000)"  cmd /k ""%ROOT%start_backend.bat""
timeout /t 4 /nobreak >nul
start "Frontend (localhost:5173)" cmd /k ""%ROOT%start_frontend.bat""
timeout /t 5 /nobreak >nul

start http://localhost:5173

echo.
echo Both servers are running in their own windows.
echo.
echo   Press any key in THIS window to STOP everything (backend + frontend).
echo   (Windows can't detect this window's X button being clicked, so please
echo    use a keypress here - or run stop_app.bat - to shut down cleanly.)
echo.
pause >nul

call "%ROOT%stop_app.bat" --from-launcher
