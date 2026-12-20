param(
    [switch]$NoLaunch
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$PyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PyCmd) {
    $PyCmd = Get-Command py -ErrorAction SilentlyContinue
}
if (-not $PyCmd) {
    Write-Error "Python 3.10+ is required. Install Python from https://www.python.org/downloads/ and re-run."
    exit 1
}

& $PyCmd.Source -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 'Python 3.10+ required')"
if ($LASTEXITCODE -ne 0) {
    exit 1
}

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment (.venv)..."
    & $PyCmd.Source -m venv .venv
}

$VenvPy = Join-Path $ScriptDir ".venv\Scripts\python.exe"
$VenvJarvis = Join-Path $ScriptDir ".venv\Scripts\jarvis.exe"

Write-Host "Upgrading pip..."
& $VenvPy -m pip install --upgrade pip | Out-Null

Write-Host "Installing JARVIS OS..."
& $VenvPy -m pip install -e ".[all]"
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Full extras failed; trying .[browser,comms]..."
    & $VenvPy -m pip install -e ".[browser,comms]"
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Falling back to core JARVIS OS package..."
        & $VenvPy -m pip install -e .
        if ($LASTEXITCODE -ne 0) {
            exit 1
        }
    }
}

Write-Host "Installing Playwright Chromium (optional browser automation)..."
try {
    & $VenvPy -m playwright install chromium
} catch {
    Write-Warning "Playwright Chromium install skipped."
}

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (configure right inside the HUD!)."
}

Write-Host ""
Write-Host "JARVIS OS installation complete!"
if ($NoLaunch) {
    Write-Host "Run '.\.venv\Scripts\jarvis.exe ui' anytime to launch the HUD."
    exit 0
}

Write-Host "Launching JARVIS OS HUD..."
& $VenvJarvis ui
