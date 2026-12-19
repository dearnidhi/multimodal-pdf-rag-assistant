@echo off
setlocal enabledelayedexpansion

echo Stopping Plant Document Assistant...
echo.

set STOPPED_ANY=0

REM Kill whatever's actually listening on the backend (8000) and frontend
REM (5173) ports. This is more reliable than closing the launcher windows by
REM title: npm run dev spawns node as a separate process that doesn't always
REM die when its parent cmd window closes, so the port is the source of truth.
for %%P in (8000 5173) do (
    for /f "tokens=5" %%A in ('netstat -ano ^| findstr ":%%P " ^| findstr "LISTENING"') do (
        echo   Stopping process on port %%P (PID %%A^)...
        taskkill /PID %%A /F >nul 2>&1
        set STOPPED_ANY=1
    )
)

REM Best-effort: also close the labeled launcher windows themselves, if
REM they're still open, so nothing visibly lingers on screen.
taskkill /FI "WINDOWTITLE eq Backend*"  /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq Frontend*" /F >nul 2>&1

echo.
if "!STOPPED_ANY!"=="1" (
    echo Done. Backend and frontend stopped.
) else (
    echo Nothing was running on ports 8000/5173 - already stopped.
)

if not "%~1"=="--from-launcher" (
    pause
)
