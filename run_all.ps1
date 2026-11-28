# Windows version of run_all.sh. Run from the atoms-recsys folder:
#   powershell -ExecutionPolicy Bypass -File run_all.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = "python"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { $py = "py" }

if (-not (Test-Path "data\train_impressions.csv")) {
    Write-Host "Copy the assignment's data files (train_impressions.csv, evaluate.py, ...) into the data folder first." -ForegroundColor Red
    exit 1
}

& $py data\baseline_popularity.py
& $py src\formula.py
& $py src\model.py
Write-Host "--- baseline"; & $py data\evaluate.py --split val --rankings data\baseline_val_rankings.csv
Write-Host "--- formula";  & $py data\evaluate.py --split val --rankings out\formula_val_rankings.csv
Write-Host "--- model";    & $py data\evaluate.py --split val --rankings out\val_rankings.csv
& $py src\checks.py
Copy-Item out\rankings_test.csv rankings_test.csv -Force
Write-Host "Done. Submit rankings_test.csv" -ForegroundColor Green
