# start_decider.ps1 — Downloads (if missing) and starts Laya-Q8_0.gguf on CPU (:8082)
# Uses existing C:\ai\agent-env\bin\current\llama-server.exe (build 13030+ with /v1/systemone)
# Budget: 0 MB VRAM, ~450-600 MB RAM — zero interference with Qwen4-35B-A3B on :8080.
param(
    [string]$LlamaServer = 'C:\ai\agent-env\bin\current\llama-server.exe',
    [string]$ModelDir = '',
    [string]$ModelFile = 'Laya-Q8_0.gguf',
    [string]$HfRepo = 'ggml-org/Laya-GGUF',
    [int]$Port = 8082,
    [int]$Threads = 6,
    [int]$Ctx = 4096,
    [switch]$DownloadOnly
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $ModelDir) { $ModelDir = Join-Path $ProjectRoot 'models\laya' }
$LogDir = Join-Path $ProjectRoot 'logs'
New-Item -ItemType Directory -Force -Path $ModelDir, $LogDir | Out-Null

$ModelPath = Join-Path $ModelDir $ModelFile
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
    '-ngl', '0',
    '-cram', '0',
    '-t', "$Threads",
    '-np', '1',
    '-c', "$Ctx",
    '-b', "$Ctx",
    '-ub', "$Ctx"
)

Write-Host "[decider] Starting llama-server (CPU, 0 MB VRAM) on 127.0.0.1:$Port ..."
$proc = Start-Process -FilePath $LlamaServer `
    -ArgumentList $argsList `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $StdoutLog `
    -RedirectStandardError $StderrLog `
    -WindowStyle Hidden `
    -PassThru

Set-Content -LiteralPath $PidFile -Value $proc.Id -Encoding ASCII

$deadline = (Get-Date).AddSeconds(45)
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

Write-Host "[decider] Running PID=$($proc.Id) on http://127.0.0.1:$Port/v1/systemone"
