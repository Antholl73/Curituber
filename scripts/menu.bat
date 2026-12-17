@echo off
setlocal EnableExtensions
set "ROOT_DIR=%~dp0.."
for %%I in ("%ROOT_DIR%") do set "ROOT_DIR=%%~fI"

if not defined WT_SESSION if not defined CURITUBER_NO_WT (
    where wt >nul 2>nul
    if not errorlevel 1 (
        start "" wt -d "%ROOT_DIR%" cmd /c ""%~f0" %*"
        exit /b 0
    )
)

chcp 65001 >nul
set "PYTHONUTF8=1"
if exist "%USERPROFILE%\.local\bin" set "PATH=%USERPROFILE%\.local\bin;%PATH%"

if not exist "%ROOT_DIR%\.venv\Scripts\curituber.exe" (
    echo [Curituber] Primera ejecucion: preparando entorno automaticamente...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT_DIR%\scripts\install.ps1" -NoShortcut
    if errorlevel 1 (
        echo.
        echo [ERROR] No se pudo completar la instalacion. Revisa el mensaje de arriba.
        pause
        exit /b 1
    )
)

"%ROOT_DIR%\.venv\Scripts\curituber.exe" menu %*
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [Curituber] El programa termino con codigo %RC%.
    pause
)
exit /b %RC%
