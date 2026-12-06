$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$GanVenv = Join-Path $ProjectRoot ".venv-gan"
$GanPython = Join-Path $GanVenv "Scripts\python.exe"
$Requirements = Join-Path $ProjectRoot "requirements-gan.txt"
$InstallMarker = Join-Path $GanVenv "requirements-installed.sha256"
$RequirementsHash = (Get-FileHash -LiteralPath $Requirements -Algorithm SHA256).Hash
$GanRuntime = Join-Path $env:TEMP "privacy_face_gan_runtime"
$ModelDir = Join-Path $ProjectRoot ".models\GANonymization"
$ModelPath = Join-Path $ModelDir "GANonymization_25.ckpt"
$ModelUrl = "https://mediastore.rz.uni-augsburg.de/get/NsLjQYey65/"

if (-not (Test-Path -LiteralPath $GanPython)) {
    python -m venv $GanVenv
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the GAN virtual environment."
    }
}

if (-not (Test-Path -LiteralPath $InstallMarker) -or
    (Get-Content -LiteralPath $InstallMarker -Raw).Trim() -ne $RequirementsHash) {
    & $GanPython -m pip install --default-timeout 300 `
        --index-url https://pypi.tuna.tsinghua.edu.cn/simple `
        -r $Requirements
    if ($LASTEXITCODE -ne 0) {
        throw "GAN dependency installation failed. Run setup_gan.ps1 again to retry."
    }
    Set-Content -LiteralPath $InstallMarker -Value $RequirementsHash -Encoding ASCII
}

if (-not (Test-Path -LiteralPath $GanRuntime)) {
    New-Item -ItemType Junction -Path $GanRuntime -Target $GanVenv | Out-Null
}

New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
if (-not (Test-Path -LiteralPath $ModelPath) -or (
        (Get-Item -LiteralPath $ModelPath).Length -lt 687127579
    )) {
    Write-Host "Downloading GANonymization checkpoint (about 687 MB)..."
    & curl.exe -L --retry 5 -C - -o $ModelPath $ModelUrl
}

$modelLength = (Get-Item -LiteralPath $ModelPath).Length
if ($modelLength -ne 687127579) {
    throw "GANonymization checkpoint is incomplete: $modelLength bytes."
}

Write-Host "GANonymization environment is ready."
Write-Host "Run gan_backend.py with: $GanRuntime\Scripts\python.exe"
