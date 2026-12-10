@echo off
title Darken Dungeon
cd /d "%~dp0"
echo ==========================================
echo   DARKEN DUNGEON - launcher
echo ==========================================
echo Folder: %cd%
echo.

rem ---- find a real Python (the Microsoft Store "python" shortcut doesn't count)
set "PY="
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY (
    python --version >nul 2>&1 && set "PY=python"
)
if not defined PY (
    python3 --version >nul 2>&1 && set "PY=python3"
)
if not defined PY (
    echo [ERROR] Python was not found.
    echo.
    echo  1. Download Python 3.12 from https://www.python.org/downloads/
    echo  2. In the installer, TICK "Add python.exe to PATH" at the bottom.
    echo  3. Close this window and double-click run.bat again.
    echo.
    echo  If you already installed it: open Windows Settings, search
    echo  "Manage app execution aliases" and switch OFF the two
    echo  "python.exe" / "python3.exe" App Installer entries.
    echo.
    pause
    exit /b 1
)

echo Using: %PY%
%PY% --version
echo.
echo Installing / checking libraries (pygame-ce, PyOpenGL, numpy)...
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Library install failed - see the messages above.
    pause
    exit /b 1
)

echo.
echo Starting the game...
%PY% main.py %*
if errorlevel 1 (
    echo.
    echo [ERROR] The game stopped with an error. Details were also saved to error_log.txt
)
echo.
pause
