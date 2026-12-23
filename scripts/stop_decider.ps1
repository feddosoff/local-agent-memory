# stop_decider.ps1 — Stops only the decider llama-server started by start_decider.ps1
$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$PidFile = Join-Path $ProjectRoot 'logs\decider.pid'

if (-not (Test-Path -LiteralPath $PidFile)) {
    Write-Host "[decider] No PID file found ($PidFile)."
    exit 0
}

$pidVal = [int](Get-Content -LiteralPath $PidFile -Raw).Trim()
$p = Get-Process -Id $pidVal -ErrorAction SilentlyContinue
if ($p -and $p.ProcessName -like 'llama-server*') {
    Stop-Process -Id $pidVal -Force
    Write-Host "[decider] Stopped PID=$pidVal."
} else {
    Write-Host "[decider] Process PID=$pidVal is not running."
}
Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
