# lam.ps1 — One-command launcher mirroring C:\ai\agent-env\scripts\agent.ps1
# No param() block so CLI flags like --out / --verbose never collide with PowerShell common parameters.
# Launcher switches (optional, stripped before forwarding to python -m lam.cli):
#   --no-auto-start   do not auto-launch main LLM or decider
#   --decider-only    auto-launch only decider (:8082), skip main LLM (:8080)

$ErrorActionPreference = 'Continue'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$AgentEnvRoot = 'C:\ai\agent-env'
$Py = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$env:LAM_CWD = (Get-Location).Path

$NoAutoStart = $false
$DeciderOnly = $false
$ForwardArgs = New-Object System.Collections.Generic.List[string]
foreach ($a in $args) {
    if ($a -eq '--no-auto-start' -or $a -eq '-NoAutoStart') { $NoAutoStart = $true; continue }
    if ($a -eq '--decider-only' -or $a -eq '-DeciderOnly') { $DeciderOnly = $true; continue }
    $ForwardArgs.Add([string]$a)
}

function Test-HttpHealth([string]$Url) {
    try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 -Uri $Url).StatusCode -eq 200 }
    catch { $false }
}

$startedMain = $false
$startedDecider = $false

if (-not $NoAutoStart) {
    if (-not (Test-HttpHealth 'http://127.0.0.1:8082/health')) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot 'scripts\start_decider.ps1')
        if ($LASTEXITCODE -eq 0 -and (Test-HttpHealth 'http://127.0.0.1:8082/health')) {
            $startedDecider = $true
        }
    }
    if ((-not $DeciderOnly) -and (-not (Test-HttpHealth 'http://127.0.0.1:8080/health'))) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot 'scripts\start_main.ps1')
        if ($LASTEXITCODE -eq 0 -and (Test-HttpHealth 'http://127.0.0.1:8080/health')) {
            $startedMain = $true
        }
    }
}

$code = 0
try {
    & $Py -m lam.cli @ForwardArgs
    $code = $LASTEXITCODE
}
finally {
    if ($startedDecider) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot 'scripts\stop_decider.ps1') *> $null
    }
    if ($startedMain) {
        $stopMain = Join-Path $AgentEnvRoot 'scripts\stop.ps1'
        if (Test-Path -LiteralPath $stopMain) {
            & powershell -NoProfile -ExecutionPolicy Bypass -File $stopMain *> $null
        }
    }
}
exit $code
