param(
    [string] $RunDir = 'runs',
    [int] $Seed = 20261108
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$Python = '../GANonymization/.venv/Scripts/python.exe'

function Run-Python {
    & $Python -u @args
    if ($LASTEXITCODE -ne 0) { throw "Python command failed: $args" }
}

Run-Python fit.py M1 --geometry runs/geometry --out "$RunDir/M1" --epochs 3 --batch 4 --seed $Seed
Run-Python fit.py M2 --geometry runs/geometry --out "$RunDir/M2" --epochs 3 --batch 4 --seed $Seed
if (!(Test-Path -LiteralPath 'runs/reference/reference.npz')) {
    Run-Python reference.py --geometry runs/geometry --out runs/reference
}
Run-Python fit.py ID --geometry runs/geometry --out "$RunDir/ID" --epochs 2 --batch 4 --seed $Seed --init "$RunDir/M2/latest.pt"
foreach ($model in 'M3','M4') {
    Run-Python fit.py $model --geometry runs/geometry --out "$RunDir/$model" --epochs 3 --batch 4 --seed $Seed --lr 0.0001 --init "$RunDir/ID/latest.pt" --reference runs/reference/reference.npz
}
foreach ($model in 'M1','M2','M3','M4') {
    Run-Python generate.py --geometry runs/geometry --checkpoint "$RunDir/$model/latest.pt" --out "$RunDir/$model/delivery" --reference runs/reference/reference.npz
}
