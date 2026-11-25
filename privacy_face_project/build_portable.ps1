param(
    [string]$Destination = (Join-Path (Split-Path -Parent $PSScriptRoot) "隐私保护人脸表情识别_Windows便携版"),
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$SourceRoot = $PSScriptRoot
$ExpectedName = "隐私保护人脸表情识别_Windows便携版"
$Destination = [System.IO.Path]::GetFullPath($Destination)

if ([System.IO.Path]::GetFileName($Destination) -ne $ExpectedName) {
    throw "Unexpected destination name: $Destination"
}
if (Test-Path -LiteralPath $Destination) {
    if (-not $Force) {
        throw "Destination already exists. Use -Force to replace it: $Destination"
    }
    Remove-Item -LiteralPath $Destination -Recurse -Force
}

New-Item -ItemType Directory -Force -Path $Destination | Out-Null

$AppFiles = @(
    "app.py",
    "portable_run.py",
    "cli.py",
    "evaluate.py",
    "gan_backend.py",
    "README.md",
    "SOURCES.md",
    "requirements.txt",
    "requirements-gan.txt",
    "PORTABLE_README.txt"
)
foreach ($file in $AppFiles) {
    Copy-Item -LiteralPath (Join-Path $SourceRoot $file) `
        -Destination (Join-Path $Destination $file) -Force
}
Copy-Item -LiteralPath (Join-Path $Destination "PORTABLE_README.txt") `
    -Destination (Join-Path $Destination "使用说明.txt") -Force

foreach ($directory in @("privacy_face", "assets", "tests")) {
    Copy-Item -LiteralPath (Join-Path $SourceRoot $directory) `
        -Destination (Join-Path $Destination $directory) -Recurse -Force
}

New-Item -ItemType Directory -Force -Path (Join-Path $Destination "vendor") | Out-Null
Copy-Item -LiteralPath (Join-Path $SourceRoot "vendor\GANonymization") `
    -Destination (Join-Path $Destination "vendor\GANonymization") -Recurse -Force
Get-ChildItem -LiteralPath (Join-Path $Destination "vendor") `
    -Directory -Recurse -Force -Filter ".git" |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }

$EmbeddedArchive = Join-Path $env:TEMP "python-3.12.10-embed-amd64.zip"
if (-not (Test-Path -LiteralPath $EmbeddedArchive) -or
    (Get-Item -LiteralPath $EmbeddedArchive).Length -ne 11133606) {
    $PythonUrl = (
        "https://repo.huaweicloud.com/python/3.12.10/" +
        "python-3.12.10-embed-amd64.zip"
    )
    & curl.exe -L --retry 5 --silent --show-error `
        -o $EmbeddedArchive $PythonUrl
}

function Copy-SitePackages {
    param([string]$Source, [string]$Target)
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    $arguments = @(
        $Source,
        $Target,
        "/E",
        "/XD",
        "__pycache__",
        "/XF",
        "*.pyc",
        "/NFL",
        "/NDL",
        "/NJH",
        "/NJS",
        "/NP"
    )
    & robocopy.exe @arguments | Out-Null
    if ($LASTEXITCODE -gt 7) {
        throw "robocopy failed with exit code $LASTEXITCODE"
    }
}

function Enable-SitePackages {
    param([string]$Runtime)
    $pth = Get-ChildItem -LiteralPath $Runtime -Filter "python*._pth" |
        Select-Object -First 1
    if (-not $pth) {
        throw "Embedded Python _pth file was not found in $Runtime"
    }
    $lines = @(Get-Content -LiteralPath $pth.FullName)
    $lines = $lines | ForEach-Object {
        ($_ -replace '^#\s*import site$', 'import site')
    }
    if ($lines -notcontains "..") {
        $lines = @("..") + @($lines)
    }
    if ($lines -notcontains "Lib\site-packages") {
        $siteIndex = [array]::IndexOf($lines, "import site")
        if ($siteIndex -lt 0) {
            $lines += "import site"
            $siteIndex = $lines.Count - 1
        }
        $before = if ($siteIndex -gt 0) {
            $lines[0..($siteIndex - 1)]
        } else {
            @()
        }
        $after = if ($siteIndex -lt $lines.Count - 1) {
            $lines[$siteIndex..($lines.Count - 1)]
        } else {
            @($lines[$siteIndex])
        }
        $lines = @($before) + @("Lib\site-packages") + @($after)
    }
    $utf8 = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllLines($pth.FullName, $lines, $utf8)
}

foreach ($runtimeName in @("main_runtime", "gan_runtime")) {
    $runtime = Join-Path $Destination $runtimeName
    Expand-Archive -LiteralPath $EmbeddedArchive `
        -DestinationPath $runtime -Force
    Enable-SitePackages -Runtime $runtime
}

Copy-SitePackages `
    -Source (Join-Path $SourceRoot ".venv\Lib\site-packages") `
    -Target (Join-Path $Destination "main_runtime\Lib\site-packages")
Copy-SitePackages `
    -Source (Join-Path $SourceRoot ".venv-gan\Lib\site-packages") `
    -Target (Join-Path $Destination "gan_runtime\Lib\site-packages")

$ModelTarget = Join-Path $Destination ".models"
New-Item -ItemType Directory -Force `
    -Path (Join-Path $ModelTarget "GANonymization") | Out-Null
Copy-Item -LiteralPath (
    Join-Path $SourceRoot ".models\GANonymization\GANonymization_25.ckpt"
) -Destination (
    Join-Path $ModelTarget "GANonymization\GANonymization_25.ckpt"
) -Force

$DeepFaceSource = Join-Path $SourceRoot (
    ".models\deepface\.deepface\weights"
)
$DeepFaceTarget = Join-Path $ModelTarget (
    "deepface\.deepface\weights"
)
New-Item -ItemType Directory -Force -Path $DeepFaceTarget | Out-Null
Copy-Item -Path (Join-Path $DeepFaceSource "*") `
    -Destination $DeepFaceTarget -Force

New-Item -ItemType Directory -Force `
    -Path (Join-Path $Destination "outputs") | Out-Null
New-Item -ItemType Directory -Force `
    -Path (Join-Path $Destination "logs") | Out-Null

$Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path -LiteralPath $Csc)) {
    throw "C# compiler was not found: $Csc"
}
& $Csc /nologo /target:winexe /codepage:65001 `
    "/out:$(Join-Path $Destination '启动.exe')" `
    (Join-Path $SourceRoot "portable_start.cs")
if ($LASTEXITCODE -ne 0) {
    throw "Failed to compile 启动.exe"
}
& $Csc /nologo /target:winexe /codepage:65001 `
    "/out:$(Join-Path $Destination '停止.exe')" `
    (Join-Path $SourceRoot "portable_stop.cs")
if ($LASTEXITCODE -ne 0) {
    throw "Failed to compile 停止.exe"
}

$env:DEEPFACE_HOME = Join-Path $Destination ".models\deepface"
$env:MPLCONFIGDIR = Join-Path $Destination ".models\matplotlib"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$mainPython = Join-Path $Destination "main_runtime\python.exe"
$ganPython = Join-Path $Destination "gan_runtime\python.exe"

& $mainPython -c (
    "import cv2, gradio, deepface, pandas, sklearn; " +
    "print('MAIN_RUNTIME_OK')"
)
if ($LASTEXITCODE -ne 0) {
    throw "Main portable runtime validation failed."
}
& $ganPython -c (
    "import torch, torchvision, mediapipe, retinaface, pytorch_lightning; " +
    "print('GAN_RUNTIME_OK')"
)
if ($LASTEXITCODE -ne 0) {
    throw "GAN portable runtime validation failed."
}

$buildInfo = @(
    "Built: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
    "Source: $SourceRoot",
    "Python: 3.12.10 embeddable",
    "GAN model: GANonymization_25.ckpt",
    "Main package groups: Gradio, DeepFace, OpenCV, ONNX Runtime",
    "GAN package groups: PyTorch CPU, Lightning, MediaPipe, RetinaFace"
)
$utf8 = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllLines(
    (Join-Path $Destination "BUILD_INFO.txt"),
    $buildInfo,
    $utf8
)

$size = (
    Get-ChildItem -LiteralPath $Destination -Recurse -File |
    Measure-Object -Property Length -Sum
).Sum
Write-Host "Portable build complete: $Destination"
Write-Host "Size: $([math]::Round($size / 1GB, 2)) GB"
