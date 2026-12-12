$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "backend")
$activate = Join-Path (Get-Location) ".venv\Scripts\Activate.ps1"
if (Test-Path $activate) {
    . $activate
}
uvicorn app.main:app --reload
