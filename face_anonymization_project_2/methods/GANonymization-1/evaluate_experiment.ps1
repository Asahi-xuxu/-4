param([switch] $IncludeReplicate)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$Python = '../GANonymization/.venv/Scripts/python.exe'
$Arguments = @(
    '-u', '../GANonymization/evaluation/formal.py',
    '--dataset', '../CelebA-HQ',
    '--pairs', 'B0', '../GANonymization/head_segmentation_run/delivery/pairs.csv',
    '--pairs', 'B1', '../GANonymization/delivery/pairs.csv',
    '--cache', '../GANonymization/evaluation/results/heldout_cuda.sqlite',
    '--test-subset', 'runs/geometry/samples.csv',
    '--target', 'runs/reference/reference.png'
)
foreach ($model in 'M1','M2','M3','M4') {
    $Arguments += @('--pairs', $model, "runs/$model/delivery/pairs.csv")
    if ($IncludeReplicate) {
        $Arguments += @('--pairs', "$model-seed2", "runs/seed2/$model/delivery/pairs.csv")
    }
}
$destination = if ($IncludeReplicate) { 'runs/comparison-two-seeds' } else { 'runs/comparison' }
& $Python @Arguments --output-dir $destination
if ($LASTEXITCODE -ne 0) { throw 'Comparison failed' }
