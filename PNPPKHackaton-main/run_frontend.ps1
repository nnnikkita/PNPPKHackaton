$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "frontend")
$activate = Join-Path (Get-Location) ".venv\Scripts\Activate.ps1"
if (Test-Path $activate) {
    . $activate
}
streamlit run app.py
