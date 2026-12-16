# INFINITO x OpenClaw (OC-02): arranca la bandeja local del colector en segundo plano, solo en 127.0.0.1:18790.
# Recibe lo que el complemento infinito-collector ve en WhatsApp y lo guarda en %USERPROFILE%\.infinito\openclaw
# (inbox.sqlite3); INFINITO Desktop lo recoge con el sensor "Chats de OpenClaw (WhatsApp)".
#   collector.token   token compartido con el complemento, legible solo por tu usuario; no se muestra ni se registra
# Sin -Texts, la bandeja no guarda el texto de ningun mensaje (solo con quien, cuando y cuantos).
# Uso:  powershell -ExecutionPolicy Bypass -File start-inbox.ps1 [-Texts]      (parar: stop-inbox.ps1)
param([switch]$Texts)
$ErrorActionPreference = "Stop"
$base = Join-Path $env:USERPROFILE ".infinito\openclaw"
$pidFile = Join-Path $base "inbox.pid"
$logs = Join-Path $base "logs"
# El codigo de infinito3: junto a los scripts en la copia del arranque automatico (runtime\src) o en el repo (src).
$src = @((Join-Path $PSScriptRoot "..\src"), (Join-Path $PSScriptRoot "..\..\..\src")) |
    Where-Object { Test-Path (Join-Path $_ "infinito3\openclaw_inbox.py") } | Select-Object -First 1
if (-not $src) { throw "No encuentro infinito3 junto a $PSScriptRoot" }
$src = (Resolve-Path $src).Path
$token = Join-Path $base "collector.token"

if (Test-Path $pidFile) {
    $old = Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue
    if ($old) { Write-Output "La bandeja ya esta en marcha (PID $($old.Id))."; exit 0 }
}
if (-not (Test-Path $token)) { throw "Falta $token" }
if (-not (Test-Path (Join-Path $src "infinito3\openclaw_inbox.py"))) { throw "No encuentro infinito3 en $src" }
$python = (Get-Command python -ErrorAction Stop).Source
New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONPATH = $src
$env:INFINITO_COLLECTOR_TOKEN = (Get-Content -Raw $token).Trim()
$env:INFINITO_COLLECTOR_TEXTS = if ($Texts) { "on" } else { "off" }
$process = Start-Process -FilePath $python -WindowStyle Hidden -PassThru `
    -ArgumentList @("-m", "infinito3.openclaw_inbox", "serve") `
    -RedirectStandardOutput (Join-Path $logs "inbox.log") -RedirectStandardError (Join-Path $logs "inbox.err.log")
Remove-Item Env:\INFINITO_COLLECTOR_TOKEN
$process.Id | Set-Content $pidFile
Write-Output "Bandeja arrancando (PID $($process.Id)), textos: $($env:INFINITO_COLLECTOR_TEXTS); registro en $logs\inbox.log"
