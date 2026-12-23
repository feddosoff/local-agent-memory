# run_tbench_slice.ps1 — Run a fast slice of official Terminal-Bench 2.0 via Harbor 0.30+
# Runs containers locally in Docker (-e docker, -n 1) with local Qwen4 (:8080) + Laya (:8082).
param(
    [ValidateSet('A0', 'A1', 'A2', 'A3', 'A4')][string]$Ablation = 'A3',
    [int]$NTasks = 10,
    [string]$Dataset = 'terminal-bench@2.0',
    [int]$MaxSteps = 25,
    [string]$JobsDir = '',
    [string[]]$TaskNames = @(),
    [double]$MinFreeRamGb = 14.0
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $JobsDir) { $JobsDir = Join-Path $ProjectRoot 'results\harbor_slice' }
$HarborExe = Join-Path $ProjectRoot '.venv\Scripts\harbor.exe'
$StopMain = 'C:\ai\agent-env\scripts\stop.ps1'
$Chime = $env:LAM_CHIME_WAV

if (-not (Test-Path -LiteralPath $HarborExe)) {
    throw "harbor.exe not found at $HarborExe. Install with: pip install harbor"
}

# 1. Verify Docker Desktop / Engine is installed and running
$dockerCmd = Get-Command docker -ErrorAction SilentlyContinue
if (-not $dockerCmd) {
    Write-Host @"
[tbench] Docker is not installed on this machine.
To run official Terminal-Bench 2.0 completely locally:
  1. Run PowerShell as Administrator:  wsl --install
     then reboot Windows.
  2. Create $env:USERPROFILE\.wslconfig with:
       [wsl2]
       memory=6GB
       processors=6
     (prevents WSL2 from starving Qwen4-35B-A3B of RAM).
  3. Install & launch Docker Desktop (WSL2 backend).
  4. Re-run this script.
"@
    exit 2
}

$ErrorActionPreference = 'Continue'
& docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[tbench] Docker is installed, but the engine is not running. Start Docker Desktop and re-run."
    exit 2
}

# 2. Verify enough free host RAM for Qwen4-35B-A3B (33.5 GB MoE shared VRAM+RAM)
$os = Get-CimInstance Win32_OperatingSystem
$ramFreeGb = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
Write-Host "[tbench] Free RAM: $ramFreeGb GB (required >= $MinFreeRamGb GB)"
if ($ramFreeGb -lt $MinFreeRamGb) {
    Write-Host "[tbench] Not enough free RAM ($ramFreeGb GB < $MinFreeRamGb GB). Close heavy apps and re-run."
    exit 3
}

$startedDec = $false
$startedMain = $false
$exitCode = 0
try {
    try { Invoke-RestMethod -Uri 'http://127.0.0.1:8082/health' -TimeoutSec 2 | Out-Null }
    catch {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot 'scripts\start_decider.ps1')
        if ($LASTEXITCODE -eq 0) { $startedDec = $true } else { throw 'Failed to start Laya decider (:8082)' }
    }

    try { Invoke-RestMethod -Uri 'http://127.0.0.1:8080/health' -TimeoutSec 2 | Out-Null }
    catch {
        $mainLog = Join-Path $ProjectRoot 'logs\main-start-harbor.log'
        New-Item -ItemType Directory -Force -Path (Split-Path $mainLog) | Out-Null
        & cmd /c "powershell -NoProfile -ExecutionPolicy Bypass -File `"$ProjectRoot\scripts\start_main.ps1`" > `"$mainLog`" 2>&1"
        if ($LASTEXITCODE -eq 0) { $startedMain = $true } else {
            Get-Content -LiteralPath $mainLog -Tail 20
            throw 'Failed to start Qwen4 (:8080)'
        }
    }

    $env:LAM_ABLATION = $Ablation
    $env:LAM_MAX_STEPS = "$MaxSteps"
    $env:LAM_CONFIG = (Join-Path $ProjectRoot 'config.toml')

    $jobName = "tbench_${Ablation}_" + (Get-Date -Format 'yyyyMMdd_HHmmss')
    $harborArgs = @(
        'run',
        '-d', $Dataset,
        '-e', 'docker',
        '-a', 'lam.eval.harbor_plugin:LamHarborAgent',
        '-n', '1',
        '-o', $JobsDir,
        '--job-name', $jobName,
        '--ae', "LAM_ABLATION=$Ablation",
        '--ae', "LAM_MAX_STEPS=$MaxSteps"
    )
    if ($NTasks -gt 0) {
        $harborArgs += @('-l', "$NTasks")
    }
    foreach ($t in $TaskNames) {
        if ($t) { $harborArgs += @('-i', $t) }
    }

    Write-Host "[tbench] Launching: harbor $($harborArgs -join ' ')"
    & $HarborExe @harborArgs
    $exitCode = $LASTEXITCODE
}
finally {
    if ($startedDec) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot 'scripts\stop_decider.ps1') *> $null
    }
    if ($startedMain -and (Test-Path -LiteralPath $StopMain)) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File $StopMain *> $null
    }
    if ($Chime -and (Test-Path -LiteralPath $Chime)) {
        (New-Object System.Media.SoundPlayer $Chime).PlaySync()
    }
}
exit $exitCode
