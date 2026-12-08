@echo off
rem Starts the Alpha Vault dashboard and opens it in the browser. Close this window to stop the dashboard.
setlocal EnableExtensions
cd /d "%~dp0"
title Alpha Vault
if exist ".venv\Scripts\python.exe" goto installed
echo.
echo   Alpha Vault is not installed in this folder yet.
echo   Run "Install Alpha Vault.cmd" first.
echo.
pause
exit /b 1

:installed
echo.
echo   Alpha Vault is running. The dashboard opens in your browser
echo   (its address is http://127.0.0.1 and the port named in app.json).
echo.
echo   Keep this window open. Closing it stops the dashboard.
echo.
".venv\Scripts\python.exe" -m vault.cli dashboard
if errorlevel 1 pause
