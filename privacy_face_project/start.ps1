$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Requirements = Join-Path $ProjectRoot "requirements.txt"
$InstallMarker = Join-Path $ProjectRoot ".venv\requirements-installed.sha256"
$RequirementsHash = (Get-FileHash -LiteralPath $Requirements -Algorithm SHA256).Hash

if (-not (Test-Path -LiteralPath $VenvPython)) {
    python -m venv (Join-Path $ProjectRoot ".venv")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the application virtual environment."
    }
}

if (-not (Test-Path -LiteralPath $InstallMarker) -or
    (Get-Content -LiteralPath $InstallMarker -Raw).Trim() -ne $RequirementsHash) {
    # A failed pip run must be retried even if it already created the venv.
    & $VenvPython -m pip install --default-timeout 120 `
        --index-url https://pypi.tuna.tsinghua.edu.cn/simple `
        -r $Requirements
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed. Run start.ps1 again to retry."
    }
    Set-Content -LiteralPath $InstallMarker -Value $RequirementsHash -Encoding ASCII
}

$env:DEEPFACE_HOME = Join-Path $ProjectRoot ".models\deepface"
$env:GRADIO_ANALYTICS_ENABLED = "False"
$env:PYTHONIOENCODING = "utf-8"
Set-Location -LiteralPath $ProjectRoot

$GanVenv = Join-Path $ProjectRoot ".venv-gan"
$GanRuntime = Join-Path $env:TEMP "privacy_face_gan_runtime"
if (Test-Path -LiteralPath $GanVenv) {
    if (-not (Test-Path -LiteralPath $GanRuntime)) {
        New-Item -ItemType Junction -Path $GanRuntime -Target $GanVenv | Out-Null
    }
}

Write-Host "Starting local application at http://127.0.0.1:7860"
& $VenvPython "app.py"
if ($LASTEXITCODE -ne 0) {
    throw "The application exited with code $LASTEXITCODE."
}
