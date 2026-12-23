# start_main.ps1 — Ensures existing Qwen4-35B-A3B server from C:\ai\agent-env is running on :8080
param(
    [string]$AgentEnvRoot = 'C:\ai\agent-env',
    [string]$Profile = 'qwen4-35b-a3b-uncensored-q4km',
    [int]$Port = 8080
)

$ErrorActionPreference = 'Stop'
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
    Write-Host "[main] Qwen4 llama-server already healthy on 127.0.0.1:$Port ($($h | ConvertTo-Json -Compress))"
    exit 0
} catch { }

$startScript = Join-Path $AgentEnvRoot 'scripts\start.ps1'
if (-not (Test-Path -LiteralPath $startScript)) {
    throw "agent-env start.ps1 not found at: $startScript"
}

Write-Host "[main] Starting $Profile via $startScript ..."
& powershell -NoProfile -ExecutionPolicy Bypass -File $startScript -Profile $Profile
exit $LASTEXITCODE
