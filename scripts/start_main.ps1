# start_main.ps1 — Ensures any configured llama-server profile from C:\ai\agent-env is running on :8080
# Resolution order for -Profile: explicit arg -> $env:LAM_LLM_MODEL -> config.toml [llm].model -> active.txt
param(
    [string]$AgentEnvRoot = 'C:\ai\agent-env',
    [string]$Profile = '',
    [int]$Port = 8080,
    [string]$ConfigPath = ''
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $ConfigPath) { $ConfigPath = Join-Path $ProjectRoot 'config.toml' }

if (-not $Profile -and $env:LAM_LLM_MODEL) {
    $Profile = $env:LAM_LLM_MODEL.Trim()
}
if (-not $Profile -and (Test-Path -LiteralPath $ConfigPath)) {
    $inLlm = $false
    foreach ($ln in Get-Content -LiteralPath $ConfigPath -Encoding UTF8) {
        if ($ln -match '^\s*\[([^\]]+)\]\s*$') { $inLlm = ($Matches[1].Trim() -eq 'llm'); continue }
        if ($inLlm -and $ln -match '^\s*model\s*=\s*"([^"]+)"') {
            $cand = $Matches[1].Trim()
            if (Test-Path -LiteralPath (Join-Path $AgentEnvRoot "profiles\$cand.json")) {
                $Profile = $cand
            }
            break
        }
    }
}
if (-not $Profile) {
    $activeFile = Join-Path $AgentEnvRoot 'profiles\active.txt'
    if (Test-Path -LiteralPath $activeFile) {
        $Profile = (Get-Content -LiteralPath $activeFile -Raw -Encoding UTF8).Trim()
    }
}

try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
    Write-Host "[main] Main LLM llama-server already healthy on 127.0.0.1:$Port ($($h | ConvertTo-Json -Compress))"
    exit 0
} catch { }

$startScript = Join-Path $AgentEnvRoot 'scripts\start.ps1'
if (-not (Test-Path -LiteralPath $startScript)) {
    throw "agent-env start.ps1 not found at: $startScript"
}

if ($Profile) {
    Write-Host "[main] Starting profile '$Profile' via $startScript ..."
    & powershell -NoProfile -ExecutionPolicy Bypass -File $startScript -Profile $Profile
} else {
    Write-Host "[main] Starting active profile via $startScript ..."
    & powershell -NoProfile -ExecutionPolicy Bypass -File $startScript
}
exit $LASTEXITCODE
