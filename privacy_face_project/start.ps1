$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    python -m venv (Join-Path $ProjectRoot ".venv")
    & $VenvPython -m pip install --default-timeout 120 `
        --index-url https://pypi.tuna.tsinghua.edu.cn/simple `
        -r (Join-Path $ProjectRoot "requirements.txt")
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
