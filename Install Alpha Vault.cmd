@echo off
rem Installs Alpha Vault into this folder: its own Python environment (.venv), its packages, two shortcuts.
rem Nothing outside this folder is changed, apart from the shortcuts on the Desktop and in the Start menu.
rem "Install Alpha Vault.cmd" --unattended   = no shortcuts and no waiting for a key (used for testing).
setlocal EnableExtensions
cd /d "%~dp0"
title Alpha Vault - install
echo.
echo   Alpha Vault - install
echo   Folder: %CD%
echo.

set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if defined PY goto have_python
python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY goto have_python
echo   Python 3.11 or newer was not found on this computer.
echo   1. Install it from https://www.python.org/downloads/
echo      and tick "Add python.exe to PATH" in its installer.
echo   2. Run this file again.
goto failed

:have_python
if exist ".venv\Scripts\python.exe" goto have_venv
echo   Creating the program's own Python environment ...
%PY% -m venv .venv
if errorlevel 1 goto failed

:have_venv
echo   Installing the Python packages. This needs the internet and takes a minute or two ...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --quiet -e .
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m vault.update --baseline
if errorlevel 1 goto failed
if /i "%~1"=="--unattended" goto done
".venv\Scripts\python.exe" tools\shortcuts.py

:done
echo.
echo   Installed.
echo   Start it with "Alpha Vault" on the Desktop or in the Start menu,
echo   or with "Alpha Vault.exe" in this folder.
echo.
if /i not "%~1"=="--unattended" pause
exit /b 0

:failed
echo.
echo   Not installed. The message above says why.
echo.
if /i not "%~1"=="--unattended" pause
exit /b 1
