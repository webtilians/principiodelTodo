# INFINITO x OpenClaw (OC-04): conecta OpenClaw a la memoria de INFINITO como una app mas, por OAuth.
# Requiere el gateway en marcha (start-gateway.ps1). Lo que hace:
#   1. Guarda en state\openclaw.json el servidor MCP "infinito", y el gateway lo aplica sin reiniciar. Solo deja ver
#      las herramientas de lectura: recall, get_memory, briefing y overview. El nombre "infinito" no se cambia: el
#      inventario de OC-01 marca sus herramientas (infinito__*) como bucle y nunca las ofrece de vuelta a INFINITO.
#   2. Pide al gateway el enlace de inicio de sesion. Entras en tu cuenta de INFINITO en el navegador y apruebas. La
#      vuelta llega al gateway en http://127.0.0.1:18789/oauth/mcp/callback, y el gateway guarda el acceso.
# Despues, en la pagina Apps de INFINITO, pon la app "OpenClaw MCP" en "Solo leer": una app nueva entra con "Todo".
# Comprobar: -Check muestra el estado guardado y, con el gateway parado (OpenClaw no lo deja de otro modo), abre una
# conexion de prueba que lista las herramientas que ve OpenClaw.
# Desconectar: desconectala en Apps (revoca al instante), o ejecuta este script con -Remove (cierra la sesion de
# OpenClaw y quita el servidor de su configuracion).
# Uso:  powershell -ExecutionPolicy Bypass -File connect-memory.ps1 [-Url https://...] [-Check] [-Remove]
# Lanzalo desde una terminal normal de Windows, como start-gateway.ps1 (alli se explica por que).
param([string]$Url = "https://infinitomemory.com/mcp", [switch]$Check, [switch]$Remove)
$ErrorActionPreference = "Stop"
$base = Join-Path $env:USERPROFILE ".infinito\openclaw"
$node = Join-Path $base "node\node-v24.24.0-win-x64\node.exe"
$entry = Join-Path $base "app\node_modules\openclaw\openclaw.mjs"
$config = Join-Path $base "state\openclaw.json"
foreach ($need in @($node, $entry, (Join-Path $base "gateway.token"), $config)) {
    if (-not (Test-Path $need)) { throw "Falta $need" }
}
$running = [bool](Get-NetTCPConnection -LocalPort 18789 -State Listen -ErrorAction SilentlyContinue)
if (-not $running -and -not $Check) {
    throw "El gateway no esta en marcha: arrancalo con start-gateway.ps1 y espera a 'ready' en logs\gateway.log."
}
# Como el gateway, la CLI no hereda claves de proveedores de modelos: no llama a ninguno.
$providerKey = '(_API_KEY|_ACCESS_KEY|_SECRET_KEY|_SECRET|_TOKEN|_PASSWORD)$|^(OPENAI|ANTHROPIC|GEMINI|GOOGLE|GROQ|DEEPGRAM|XAI|OPENROUTER|ELEVENLABS|MISTRAL|DASHSCOPE|OLLAMA|AZURE|AWS|COHERE|TOGETHER|FIREWORKS|PERPLEXITY|HF|HUGGINGFACE|MINIMAX|MOONSHOT|DEEPSEEK|ASSEMBLYAI|SENSEAUDIO|CLAWROUTER)_'
Get-ChildItem Env: | Where-Object { $_.Name -match $providerKey } | ForEach-Object { Remove-Item "Env:\$($_.Name)" }
$env:OPENCLAW_STATE_DIR = Join-Path $base "state"
$env:OPENCLAW_CONFIG_PATH = $config
$env:OPENCLAW_GATEWAY_TOKEN = (Get-Content -Raw (Join-Path $base "gateway.token")).Trim()

function Invoke-OpenClaw {
    & $node $entry @args
    if ($LASTEXITCODE) { throw "openclaw $($args -join ' ') termino con el codigo $LASTEXITCODE" }
}

try {
    $saved = (Get-Content -Raw $config | ConvertFrom-Json).mcp
    $known = $saved -and $saved.servers -and $saved.servers.infinito
    if ($Check) {
        if (-not $known) { throw "OpenClaw no tiene el servidor infinito: ejecuta este script sin -Check." }
        Invoke-OpenClaw mcp status --verbose
        if ($running) {
            Write-Output "La conexion de prueba (openclaw mcp probe) solo funciona con el gateway parado: stop-gateway.ps1, este script con -Check y start-gateway.ps1."
        } else {
            Invoke-OpenClaw mcp probe infinito --json
        }
        return
    }
    if ($Remove) {
        if ($known) {
            Invoke-OpenClaw mcp logout infinito
            Invoke-OpenClaw mcp unset infinito
        }
        Write-Output "OpenClaw ya no tiene acceso a la memoria. Desconecta tambien la app en la pagina Apps de INFINITO."
        return
    }
    if (-not $known) {
        Invoke-OpenClaw mcp add infinito --url $Url --transport streamable-http --auth oauth
    }
    Invoke-OpenClaw mcp tools infinito --include "recall,get_memory,briefing,overview"
    Invoke-OpenClaw mcp login infinito
    Write-Output "Ahora, en la pagina Apps de INFINITO, pon la app 'OpenClaw MCP' en 'Solo leer'."
} finally {
    Remove-Item Env:\OPENCLAW_GATEWAY_TOKEN -ErrorAction SilentlyContinue
}
