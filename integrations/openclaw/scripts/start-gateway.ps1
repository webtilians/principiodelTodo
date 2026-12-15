# INFINITO x OpenClaw: arranca el gateway piloto en segundo plano, solo en 127.0.0.1:18789.
# Instalacion (docs/INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md): todo en %USERPROFILE%\.infinito\openclaw
#   node\node-v24.24.0-win-x64   Node portatil (no toca el Node global)
#   app\                         openclaw@2026.12.12 instalado con npm
#   state\openclaw.json          configuracion (OPENCLAW_STATE_DIR / OPENCLAW_CONFIG_PATH)
#   gateway.token                token del gateway, legible solo por tu usuario; no se muestra ni se registra
# Uso:  powershell -ExecutionPolicy Bypass -File start-gateway.ps1      (parar: stop-gateway.ps1)
$ErrorActionPreference = "Stop"
$base = Join-Path $env:USERPROFILE ".infinito\openclaw"
$node = Join-Path $base "node\node-v24.24.0-win-x64"
$app = Join-Path $base "app"
$entry = Join-Path $app "node_modules\openclaw\openclaw.mjs"
$pidFile = Join-Path $base "gateway.pid"
$logs = Join-Path $base "logs"

if (Test-Path $pidFile) {
    $old = Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue
    if ($old) { Write-Output "El gateway ya esta en marcha (PID $($old.Id))."; exit 0 }
}
foreach ($need in @((Join-Path $node "node.exe"), $entry, (Join-Path $base "gateway.token"), (Join-Path $base "state\openclaw.json"))) {
    if (-not (Test-Path $need)) { throw "Falta $need" }
}
New-Item -ItemType Directory -Force $logs | Out-Null
$env:PATH = "$node;$env:PATH"
$env:OPENCLAW_STATE_DIR = Join-Path $base "state"
$env:OPENCLAW_CONFIG_PATH = Join-Path $base "state\openclaw.json"
$env:OPENCLAW_GATEWAY_TOKEN = (Get-Content -Raw (Join-Path $base "gateway.token")).Trim()
$process = Start-Process -FilePath (Join-Path $node "node.exe") -WorkingDirectory $app -WindowStyle Hidden -PassThru `
    -ArgumentList @("`"$entry`"", "gateway", "--bind", "loopback", "--port", "18789", "--auth", "token") `
    -RedirectStandardOutput (Join-Path $logs "gateway.log") -RedirectStandardError (Join-Path $logs "gateway.err.log")
Remove-Item Env:\OPENCLAW_GATEWAY_TOKEN
$process.Id | Set-Content $pidFile
Write-Output "Gateway arrancando (PID $($process.Id)); registro en $logs\gateway.log"
