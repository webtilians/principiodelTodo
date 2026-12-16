# INFINITO x OpenClaw: arranca el gateway piloto en segundo plano, solo en 127.0.0.1:18789.
# Instalacion (docs/INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md): todo en %USERPROFILE%\.infinito\openclaw
#   node\node-v24.24.0-win-x64   Node portatil (no toca el Node global)
#   app\                         openclaw@2026.12.12 instalado con npm
#   state\openclaw.json          configuracion (OPENCLAW_STATE_DIR / OPENCLAW_CONFIG_PATH)
#   gateway.token                token del gateway, legible solo por tu usuario; no se muestra ni se registra
#   collector.token              (OC-02, opcional) token del colector infinito-collector hacia la bandeja de INFINITO
# Uso:  powershell -ExecutionPolicy Bypass -File start-gateway.ps1      (parar: stop-gateway.ps1)
# Lanzalo desde una terminal normal de Windows. Un proceso que nace dentro de una app empaquetada (MSIX, por ejemplo
# los comandos que ejecuta un asistente dentro de su app de escritorio) ve una copia privada de %LOCALAPPDATA%, donde
# OpenClaw guarda sus bloqueos; si conviven las dos copias, falla con "failed to acquire gateway state ownership"
# (error de Windows 4395). Tarda unos 110 s en escribir "ready" en logs\gateway.log.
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
# OpenClaw usa por su cuenta cualquier clave de proveedor que encuentre en el entorno: con OPENAI_API_KEY transcribe
# los audios de WhatsApp en la nube de OpenAI, a cuenta de esa clave (comprobado el 16/12/2026). El gateway pasivo no
# llama a ningun modelo, asi que no hereda ninguna: se quitan de este proceso (solo de el) antes de lanzarlo.
$providerKey = '(_API_KEY|_ACCESS_KEY|_SECRET_KEY|_SECRET|_TOKEN|_PASSWORD)$|^(OPENAI|ANTHROPIC|GEMINI|GOOGLE|GROQ|DEEPGRAM|XAI|OPENROUTER|ELEVENLABS|MISTRAL|DASHSCOPE|OLLAMA|AZURE|AWS|COHERE|TOGETHER|FIREWORKS|PERPLEXITY|HF|HUGGINGFACE|MINIMAX|MOONSHOT|DEEPSEEK|ASSEMBLYAI|SENSEAUDIO|CLAWROUTER)_'
$withheld = @(Get-ChildItem Env: | Where-Object { $_.Name -match $providerKey })
foreach ($variable in $withheld) { Remove-Item "Env:\$($variable.Name)" }
if ($withheld.Count) { Write-Output "El gateway no hereda $($withheld.Count) claves de proveedores del entorno." }
$env:PATH = "$node;$env:PATH"
$env:OPENCLAW_STATE_DIR = Join-Path $base "state"
$env:OPENCLAW_CONFIG_PATH = Join-Path $base "state\openclaw.json"
$env:OPENCLAW_GATEWAY_TOKEN = (Get-Content -Raw (Join-Path $base "gateway.token")).Trim()
$collectorToken = Join-Path $base "collector.token"
if (Test-Path $collectorToken) { $env:INFINITO_COLLECTOR_TOKEN = (Get-Content -Raw $collectorToken).Trim() }
$process = Start-Process -FilePath (Join-Path $node "node.exe") -WorkingDirectory $app -WindowStyle Hidden -PassThru `
    -ArgumentList @("`"$entry`"", "gateway", "--bind", "loopback", "--port", "18789", "--auth", "token") `
    -RedirectStandardOutput (Join-Path $logs "gateway.log") -RedirectStandardError (Join-Path $logs "gateway.err.log")
Remove-Item Env:\OPENCLAW_GATEWAY_TOKEN
Remove-Item Env:\INFINITO_COLLECTOR_TOKEN -ErrorAction SilentlyContinue
$process.Id | Set-Content $pidFile
Write-Output "Gateway arrancando (PID $($process.Id)); registro en $logs\gateway.log"
