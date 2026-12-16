# INFINITO x OpenClaw (OC-02): lo que ejecuta la tarea programada al iniciar sesion en Windows.
# Arranca la bandeja (sin textos) y despues el gateway; cada uno no hace nada si ya esta en marcha.
# Lo instala install-autostart.ps1 en %USERPROFILE%\.infinito\openclaw\runtime\scripts.
$ErrorActionPreference = "Continue"
$logs = Join-Path $env:USERPROFILE ".infinito\openclaw\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs "autostart.log"
"$(Get-Date -Format s) arranque automatico" | Add-Content $log
foreach ($script in @("start-inbox.ps1", "start-gateway.ps1")) {
    try {
        & (Join-Path $PSScriptRoot $script) 2>&1 | ForEach-Object { "$(Get-Date -Format s) $script $_" } | Add-Content $log
    } catch {
        "$(Get-Date -Format s) $script fallo: $($_.Exception.Message)" | Add-Content $log
    }
}
