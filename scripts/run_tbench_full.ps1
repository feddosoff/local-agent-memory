# run_tbench_full.ps1 — Overnight full run of official Terminal-Bench 2.1 via Harbor 0.30+
# Model-agnostic: swap any main LLM profile (-MainProfile) and any /v1/systemone decider (-DeciderModelPath/-DeciderHfRepo/-DeciderModelFile).
param(
    [ValidateSet('A0', 'A1', 'A2', 'A3', 'A4')][string]$Ablation = 'A3',
    [string]$Dataset = 'terminal-bench/terminal-bench-2-1',
    [int]$MaxSteps = 60,
    [int]$TimeoutS = 1200,
    [string]$JobsDir = '',
    [string]$MainProfile = '',
    [string]$MainUrl = '',
    [int]$CtxSize = 0,
    [int]$MaxOutputTokens = 0,
    [string]$DeciderModelPath = '',
    [string]$DeciderHfRepo = '',
    [string]$DeciderModelFile = '',
    [int]$DeciderNgl = 0,
    [int]$DeciderThreads = 0,
    [int]$DeciderCtx = 0
)

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $JobsDir) { $JobsDir = Join-Path $ProjectRoot 'results\harbor_full' }

$passArgs = @{
    Ablation = $Ablation
    NTasks   = 0
    Dataset  = $Dataset
    MaxSteps = $MaxSteps
    TimeoutS = $TimeoutS
    JobsDir  = $JobsDir
}
if ($MainProfile) { $passArgs['MainProfile'] = $MainProfile }
if ($MainUrl) { $passArgs['MainUrl'] = $MainUrl }
if ($CtxSize -gt 0) { $passArgs['CtxSize'] = $CtxSize }
if ($MaxOutputTokens -gt 0) { $passArgs['MaxOutputTokens'] = $MaxOutputTokens }
if ($DeciderModelPath) { $passArgs['DeciderModelPath'] = $DeciderModelPath }
if ($DeciderHfRepo) { $passArgs['DeciderHfRepo'] = $DeciderHfRepo }
if ($DeciderModelFile) { $passArgs['DeciderModelFile'] = $DeciderModelFile }
if ($DeciderNgl -gt 0) { $passArgs['DeciderNgl'] = $DeciderNgl }
if ($DeciderThreads -gt 0) { $passArgs['DeciderThreads'] = $DeciderThreads }
if ($DeciderCtx -gt 0) { $passArgs['DeciderCtx'] = $DeciderCtx }

& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'run_tbench_slice.ps1') @passArgs
exit $LASTEXITCODE
