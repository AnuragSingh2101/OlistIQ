# OlistIQ FastAPI Backend Launcher
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Run .\setup.ps1 first."
    exit 1
}

& $VenvPython -c "import uvicorn, fastapi" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Required backend packages (uvicorn, fastapi) are not installed in .venv. Run .\setup.ps1 first."
    exit 1
}

Write-Host "Starting OlistIQ FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Write-Host "API Docs: http://127.0.0.1:8000/docs" -ForegroundColor Gray
& $VenvPython -m uvicorn src.olist_ai.api.main:app --reload --host 127.0.0.1 --port 8000
