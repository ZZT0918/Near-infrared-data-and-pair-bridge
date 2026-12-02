$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ProjectDir ".venv-pack"
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"

Set-Location $ProjectDir

if (-not (Test-Path $PythonExe)) {
    python -m venv $VenvDir
}

& $PythonExe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip."
}

& $PythonExe -m pip install -r requirements.txt xgboost lightgbm pyinstaller
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install build dependencies."
}

& $PythonExe -m PyInstaller --noconfirm --clean HyperSpec_NIR_System.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

Write-Host ""
Write-Host "Build complete:"
Write-Host "  $(Join-Path $ProjectDir 'dist\HyperSpec_NIR_System.exe')"
