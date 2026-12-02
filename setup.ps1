# OlistIQ Setup Script (Windows PowerShell)
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating virtual environment in .venv..." -ForegroundColor Cyan
    python -m venv .venv
}

if (-not (Test-Path $VenvPython)) {
    Write-Error "Failed to locate $VenvPython. Ensure Python 3.10+ is installed and on PATH."
    exit 1
}

Write-Host "Using Python: $VenvPython" -ForegroundColor Green
& $VenvPython --version

Write-Host "Upgrading pip, setuptools, and wheel..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip setuptools wheel

Write-Host "Installing dependencies from requirements.txt..." -ForegroundColor Cyan
& $VenvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")

Write-Host "Verifying installed packages..." -ForegroundColor Cyan
& $VenvPython -m pip check

Write-Host "Setup complete! You can now run .\run_backend.ps1 and .\run_dashboard.ps1" -ForegroundColor Green
