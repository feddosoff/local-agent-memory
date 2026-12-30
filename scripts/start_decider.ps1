# start_decider.ps1 — Downloads (if missing) and starts ANY llama-server /v1/systemone decision model
# Supports Laya, Julia-1, Kev-4B, Lev, OpenJev, Clef, etc. Defaults are read from config.toml [decider].
param(
    [string]$LlamaServer = 'C:\ai\agent-env\bin\current\llama-server.exe',
    [string]$ConfigPath = '',
    [string]$ModelPath = '',
    [string]$ModelDir = '',
    [string]$ModelFile = '',
    [string]$HfRepo = '',
    [int]$Port = 0,
    [int]$Ngl = 0,
    [int]$Cram = 0,
    [int]$Threads = 0,
    [int]$Ctx = 0,
    [switch]$DownloadOnly
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $ConfigPath) { $ConfigPath = Join-Path $ProjectRoot 'config.toml' }

# Read defaults from config.toml [decider]
$cfgVals = @{}
if (Test-Path -LiteralPath $ConfigPath) {
    $inSec = $false
    foreach ($ln in Get-Content -LiteralPath $ConfigPath -Encoding UTF8) {
        if ($ln -match '^\s*\[([^\]]+)\]\s*$') { $inSec = ($Matches[1].Trim() -eq 'decider'); continue }
        if (-not $inSec) { continue }
        if ($ln -match '^\s*([a-z_]+)\s*=\s*"([^"]*)"') { $cfgVals[$Matches[1]] = $Matches[2] }
        elseif ($ln -match '^\s*([a-z_]+)\s*=\s*(\d+)\s*$') { $cfgVals[$Matches[1]] = [int]$Matches[2] }
    }
}

if (-not $HfRepo) { $HfRepo = if ($cfgVals['model_hf_repo']) { [string]$cfgVals['model_hf_repo'] } else { 'ggml-org/Laya-GGUF' } }
if (-not $ModelFile) {
    $ModelFile = if ($env:LAM_DECIDER_MODEL_FILE) { $env:LAM_DECIDER_MODEL_FILE }
                 elseif ($cfgVals['model_filename']) { [string]$cfgVals['model_filename'] }
                 else { 'Laya-Q8_0.gguf' }
}
if (-not $ModelPath) {
    if ($env:LAM_DECIDER_MODEL_PATH) { $ModelPath = $env:LAM_DECIDER_MODEL_PATH }
    elseif ($ModelDir) { $ModelPath = Join-Path $ModelDir $ModelFile }
    elseif ($cfgVals['model_path']) { $ModelPath = [string]$cfgVals['model_path'] }
    else { $ModelPath = "models\laya\$ModelFile" }
}
if (-not [IO.Path]::IsPathRooted($ModelPath)) { $ModelPath = Join-Path $ProjectRoot $ModelPath }
if ($Port -le 0) {
    if ($cfgVals['base_url'] -and ([string]$cfgVals['base_url'] -match ':(\d+)')) { $Port = [int]$Matches[1] }
    else { $Port = 8082 }
}
if ($Threads -le 0) { $Threads = if ($cfgVals['threads']) { [int]$cfgVals['threads'] } else { 6 } }
if ($Ctx -le 0) { $Ctx = if ($cfgVals['ctx_size']) { [int]$cfgVals['ctx_size'] } else { 4096 } }

$LogDir = Join-Path $ProjectRoot 'logs'
$ModelParent = Split-Path -Parent $ModelPath
New-Item -ItemType Directory -Force -Path $ModelParent, $LogDir | Out-Null

$PidFile = Join-Path $LogDir 'decider.pid'
$StdoutLog = Join-Path $LogDir 'decider.stdout.log'
$StderrLog = Join-Path $LogDir 'decider.stderr.log'

if (-not (Test-Path -LiteralPath $LlamaServer)) {
    throw "llama-server.exe not found at: $LlamaServer"
}

if (-not (Test-Path -LiteralPath $ModelPath)) {
    $url = "https://huggingface.co/$HfRepo/resolve/main/$ModelFile"
    Write-Host "[decider] Downloading $ModelFile from $url ..."
    & curl.exe -fL -C - -o $ModelPath $url
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $ModelFile (exit $LASTEXITCODE)" }
    $sizeMb = [math]::Round((Get-Item -LiteralPath $ModelPath).Length / 1MB, 1)
    Write-Host "[decider] Downloaded $ModelPath ($sizeMb MB)"
}

if ($DownloadOnly) {
    Write-Host "[decider] DownloadOnly complete: $ModelPath"
    exit 0
}

# Check if already healthy on $Port
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
    Write-Host "[decider] Already running and healthy on 127.0.0.1:$Port ($($h | ConvertTo-Json -Compress))"
    exit 0
} catch { }

$argsList = @(
    '-m', $ModelPath,
    '--host', '127.0.0.1',
    '--port', "$Port",
    '-ngl', "$Ngl",
    '-cram', "$Cram",
    '-t', "$Threads",
    '-np', '1',
    '-c', "$Ctx",
    '-b', "$Ctx",
    '-ub', "$Ctx"
)

Write-Host "[decider] Starting $(Split-Path -Leaf $ModelPath) (-ngl $Ngl -cram $Cram -t $Threads -c $Ctx) on 127.0.0.1:$Port ..."
$proc = Start-Process -FilePath $LlamaServer `
    -ArgumentList $argsList `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $StdoutLog `
    -RedirectStandardError $StderrLog `
    -WindowStyle Hidden `
    -PassThru

Set-Content -LiteralPath $PidFile -Value $proc.Id -Encoding ASCII

$deadline = (Get-Date).AddSeconds(60)
$healthy = $false
while ((Get-Date) -lt $deadline) {
    if ($proc.HasExited) {
        $errTail = if (Test-Path $StderrLog) { (Get-Content $StderrLog -Tail 25) -join "`n" } else { '' }
        throw "[decider] llama-server exited early (code $($proc.ExitCode)):`n$errTail"
    }
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        if ($r.status -eq 'ok') { $healthy = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 400
}

if (-not $healthy) {
    throw "[decider] Timed out waiting for http://127.0.0.1:$Port/health"
}

Write-Host "[decider] Running $(Split-Path -Leaf $ModelPath) PID=$($proc.Id) on http://127.0.0.1:$Port/v1/systemone"
