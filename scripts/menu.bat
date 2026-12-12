@echo off
setlocal
set "ROOT_DIR=%~dp0.."
if exist "%ROOT_DIR%\.venv\Scripts\curituber.exe" (
    "%ROOT_DIR%\.venv\Scripts\curituber.exe" menu %*
) else (
    uv run --project "%ROOT_DIR%" curituber menu %*
)
endlocal
