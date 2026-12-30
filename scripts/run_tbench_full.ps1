# run_tbench_full.ps1 — Overnight full run of official Terminal-Bench 2.1 via Harbor 0.30+
# Runs all tasks sequentially (-n 1) in local Docker with Qwen4-35B-A3B (:8080) + Laya-Q8_0 (:8082).
param(
    [ValidateSet('A0', 'A1', 'A2', 'A3', 'A4')][string]$Ablation = 'A3',
    [string]$Dataset = 'terminal-bench/terminal-bench-2-1',
    [int]$MaxSteps = 60,
    [int]$TimeoutS = 1200,
    [string]$JobsDir = ''
)

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $JobsDir) { $JobsDir = Join-Path $ProjectRoot 'results\harbor_full' }

& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'run_tbench_slice.ps1') `
    -Ablation $Ablation `
    -NTasks 0 `
    -Dataset $Dataset `
    -MaxSteps $MaxSteps `
    -TimeoutS $TimeoutS `
    -JobsDir $JobsDir
exit $LASTEXITCODE
