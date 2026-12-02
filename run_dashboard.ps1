# OlistIQ Streamlit Dashboard Launcher
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Run .\setup.ps1 first."
    exit 1
}

& $VenvPython -c "import streamlit, pandas, plotly" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Required dashboard packages (streamlit, pandas, plotly) are not installed in .venv. Run .\setup.ps1 first."
    exit 1
}

Write-Host "Starting OlistIQ Streamlit Dashboard on http://localhost:8501 ..." -ForegroundColor Cyan
& $VenvPython -m streamlit run (Join-Path $PSScriptRoot "app.py")
