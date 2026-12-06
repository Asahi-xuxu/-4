$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$TestRoot = Join-Path $ProjectRoot 'outputs\startup-regression'
New-Item -ItemType Directory -Path $TestRoot -Force | Out-Null
$global:InstallCalls = 0
$global:LaunchCalls = 0
$global:FailCreate = $false
$global:FailInstall = $false
function global:Invoke-TestCreate {
    $global:LASTEXITCODE = 0
    if ($global:FailCreate) { $global:LASTEXITCODE = 1; return }
    New-Item -ItemType Directory -Path (Join-Path $args[-1] 'Scripts') -Force | Out-Null
    Set-Content -LiteralPath (Join-Path $args[-1] 'Scripts\python.exe') -Value 'test placeholder'
}
function global:Invoke-TestPython {
    $global:LASTEXITCODE = 0
    if ($args[0] -eq '-m') {
        $global:InstallCalls++
        if ($global:FailInstall) { $global:LASTEXITCODE = 1 }
    } else { $global:LaunchCalls++ }
}
function Assert-True($Condition, $Message) { if (-not $Condition) { throw $Message } }
function Assert-Failure($Script, $Message) {
    $failed = $false
    try { & $Script } catch { $failed = $_.Exception.Message -like $Message }
    Assert-True $failed "Expected failure matching: $Message"
}
foreach ($Name in @('start', 'setup_gan')) {
    $CaseRoot = Join-Path $TestRoot ($Name + '-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $CaseRoot | Out-Null
    Copy-Item -LiteralPath (Join-Path $ProjectRoot 'config.json') -Destination $CaseRoot
    $RequirementsName = if ($Name -eq 'start') { 'requirements.txt' } else { 'requirements-gan.txt' }
    Copy-Item -LiteralPath (Join-Path $ProjectRoot $RequirementsName) -Destination $CaseRoot
    $Source = Get-Content -LiteralPath (Join-Path $ProjectRoot ($Name + '.ps1')) -Raw
    $Source = $Source.Replace('python -m venv', 'Invoke-TestCreate -m venv').Replace('& $VenvPython', 'Invoke-TestPython').Replace('& $GanPython', 'Invoke-TestPython')
    if ($Name -eq 'setup_gan') {
        # Stop after environment setup: no junctions, weights, or network access.
        $Source = $Source.Substring(0, $Source.IndexOf('if (-not (Test-Path -LiteralPath $GanRuntime))'))
    }
    $Script = Join-Path $CaseRoot ($Name + '.ps1')
    Set-Content -LiteralPath $Script -Value $Source -Encoding utf8
    $Venv = Join-Path $CaseRoot $(if ($Name -eq 'start') { '.venv' } else { '.venv-gan' })
    $Marker = Join-Path $Venv 'requirements-installed.sha256'
    $global:FailCreate = $true
    $global:InstallCalls = 0
    Assert-Failure $Script '*Failed to create*'
    Assert-True ($global:InstallCalls -eq 0) 'pip ran after venv creation failed'
    $global:FailCreate = $false
    $global:FailInstall = $true
    $global:LaunchCalls = 0
    Assert-Failure $Script '*dependency installation failed*'
    Assert-True (-not (Test-Path -LiteralPath $Marker)) 'Failed installation was marked complete'
    Assert-True ($global:LaunchCalls -eq 0) 'Application launched after pip failed'
    $global:FailInstall = $false
    & $Script
    Assert-True ($global:InstallCalls -eq 2) 'Failed installation was not retried'
    Assert-True (Test-Path -LiteralPath $Marker) 'Successful installation was not marked complete'
    & $Script
    Assert-True ($global:InstallCalls -eq 2) 'Unchanged successful installation was repeated'
    Add-Content -LiteralPath (Join-Path $CaseRoot $RequirementsName) -Value '# test change'
    & $Script
    Assert-True ($global:InstallCalls -eq 3) 'Changed requirements did not trigger installation'
    Write-Host "PASS: $Name creation failure, install failure, retry, cache and requirements change"
}
Set-Location -LiteralPath $ProjectRoot
