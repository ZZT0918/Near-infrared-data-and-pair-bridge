@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "VENV_DIR=%~dp0.venv"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
set "BOOTSTRAP="

py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 set "BOOTSTRAP=py -3.12"

if not defined BOOTSTRAP py -3.11 -c "import sys" >nul 2>nul
if not defined BOOTSTRAP if not errorlevel 1 set "BOOTSTRAP=py -3.11"

if not defined BOOTSTRAP py -3.10 -c "import sys" >nul 2>nul
if not defined BOOTSTRAP if not errorlevel 1 set "BOOTSTRAP=py -3.10"

if not defined BOOTSTRAP python -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)" >nul 2>nul
if not defined BOOTSTRAP if not errorlevel 1 set "BOOTSTRAP=python"

if not defined BOOTSTRAP goto :no_python

set "VENV_READY=0"
if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" -c "import sys" >nul 2>nul
    if not errorlevel 1 set "VENV_READY=1"
)

if "%VENV_READY%"=="1" goto :venv_ready

if exist "%VENV_DIR%" (
    echo [HyperSpec] The existing local Python environment is not usable on this computer.
    echo [HyperSpec] Rebuilding it now...
    rmdir /s /q "%VENV_DIR%"
    if exist "%PYTHON_EXE%" goto :venv_failed
)

echo [HyperSpec] Creating the local Python environment...
%BOOTSTRAP% -m venv "%VENV_DIR%"
if errorlevel 1 goto :install_failed

if not exist "%PYTHON_EXE%" goto :venv_failed
"%PYTHON_EXE%" -c "import sys" >nul 2>nul
if errorlevel 1 goto :venv_failed

:venv_ready
"%PYTHON_EXE%" -c "import PySide6, numpy, pandas, scipy, sklearn, matplotlib, openpyxl, joblib, pywt, spectral" >nul 2>nul
if errorlevel 1 (
    echo [HyperSpec] Installing dependencies. This may take several minutes...
    "%PYTHON_EXE%" -m pip install --upgrade pip
    if errorlevel 1 goto :install_failed
    "%PYTHON_EXE%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 goto :install_failed
)

echo [HyperSpec] Starting...
"%PYTHON_EXE%" "%~dp0main.py"
if errorlevel 1 goto :run_failed
exit /b 0

:no_python
echo.
echo Python 3.10-3.12 was not found.
echo Install Python from https://www.python.org/downloads/ and enable "Add Python to PATH".
echo.
pause
exit /b 1

:venv_failed
echo.
echo Failed to create a usable local Python environment.
echo Delete the .venv folder from this project and run this file again.
echo.
pause
exit /b 1

:install_failed
echo.
echo Failed to create the environment or install dependencies.
echo Check the network connection and run this file again.
echo.
pause
exit /b 1

:run_failed
echo.
echo The application exited with an error.
echo Check the output above and the files under the outputs\logs directory.
echo.
pause
exit /b 1
