$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

# Start Ollama if it is installed but its local API is not running.
$ollamaExe = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
try { $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 }
catch {
    if (Test-Path -LiteralPath $ollamaExe) {
        Start-Process -FilePath $ollamaExe -ArgumentList 'serve' -WindowStyle Hidden
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            Start-Sleep -Seconds 1
            try { $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2; break } catch {}
        }
    } else {
        throw 'Install Ollama from https://ollama.com/download, then double-click Start.bat again.'
    }
}

$modelConfigPath = Join-Path $PSScriptRoot 'models.json'
$modelConfig = Get-Content -LiteralPath $modelConfigPath -Raw | ConvertFrom-Json
$tags = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 10
foreach ($model in $modelConfig.models | Where-Object provider -eq 'ollama') {
    if (-not ($tags.models | Where-Object name -eq $model.model)) {
        Write-Host "Downloading $($model.model) for the first run..."
        & $ollamaExe pull $model.model
        if ($LASTEXITCODE -ne 0) { throw "Could not download $($model.model). Check your internet and run Start.bat again." }
    }
}

$nodeCommand = Get-Command node -ErrorAction SilentlyContinue
if ($nodeCommand) {
    $routerNodePath = $nodeCommand.Source
} else {
    $runtimePattern = Join-Path $env:ProgramFiles 'WindowsApps\OpenAI.CodexPrimaryRuntime.*\dependencies\node\bin\node.exe'
    $routerNodePath = Get-ChildItem -Path $runtimePattern -File -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $routerNodePath) { throw 'Node.js 20 or newer is required. Install it or start this project from Codex.' }
$port = 8787
while ($port -lt 8800 -and (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)) { $port++ }
if ($port -ge 8800) { throw 'Ports 8787–8799 are busy. Close another copy of AI Task Team and try again.' }
$env:ROUTER_PORT = [string]$port
$url = "http://127.0.0.1:$port"
Write-Host 'Starting Relay. Your browser will open automatically. Press Ctrl+C to stop.'
$edgePaths = @(
    (Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'),
    (Join-Path $env:ProgramFiles 'Microsoft\Edge\Application\msedge.exe')
)
$edgePath = $edgePaths | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
if ($edgePath) {
    Start-Process -FilePath $edgePath -ArgumentList "--app=$url"
} else {
    throw 'Microsoft Edge is required to open Relay as a standalone app window. Install Edge and try again.'
}
& $routerNodePath (Join-Path $PSScriptRoot 'server.mjs')
