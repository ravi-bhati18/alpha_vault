@echo off
rem Installs the latest release into this folder. Your data, logs, .env and settings are kept.
rem Close Alpha Vault first (the "Alpha Vault" window), then run this file.
setlocal EnableExtensions
cd /d "%~dp0"
title Alpha Vault - update
if exist ".venv\Scripts\python.exe" goto installed
echo.
echo   Alpha Vault is not installed in this folder yet. Run "Install Alpha Vault.cmd" first.
echo.
pause
exit /b 1

:installed
echo.
".venv\Scripts\python.exe" -m vault.cli update
echo.
pause
