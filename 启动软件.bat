@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "VENV_DIR=%~dp0.venv"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
set "BOOTSTRAP="

where py >nul 2>nul
if not errorlevel 1 set "BOOTSTRAP=py -3"

if not defined BOOTSTRAP (
    where python >nul 2>nul
    if not errorlevel 1 set "BOOTSTRAP=python"
)

if not defined BOOTSTRAP goto :no_python

if not exist "%PYTHON_EXE%" (
    echo [HyperSpec] Creating the local Python environment...
    %BOOTSTRAP% -m venv "%VENV_DIR%"
    if errorlevel 1 goto :install_failed
)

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
