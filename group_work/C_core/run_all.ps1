# Run six datasets, using the same course-sized schedule and existing result files.
param([int]$Epochs=50, [int[]]$Seeds=@(1,2,3))
$ErrorActionPreference='Stop'
$repo = Resolve-Path (Join-Path $PSScriptRoot '../..')
$python = Join-Path $repo '.venv/Scripts/python.exe'
$env:PYTHONUTF8='1'
Push-Location $repo
try {
    foreach ($dataset in @('PROTEINS','IMDB-MULTI','NCI1','DD','REDDIT-BINARY','COLLAB')) {
        & $python -u group_work/C_core/run_core.py --dataset $dataset --epochs $Epochs --seeds @Seeds --methods UniImb GIN GIN-up
        if ($LASTEXITCODE -ne 0) { throw "$dataset training failed with code $LASTEXITCODE" }
        & $python group_work/C_core/summarize.py --epochs $Epochs --dataset $dataset
        if ($LASTEXITCODE -ne 0) { throw "$dataset summary failed with code $LASTEXITCODE" }
    }
    & $python group_work/C_core/summarize.py --epochs $Epochs --all
    if ($LASTEXITCODE -ne 0) { throw "Summary failed with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
