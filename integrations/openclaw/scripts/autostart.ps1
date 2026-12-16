# INFINITO x OpenClaw (OC-02): lo que ejecuta la tarea programada al iniciar sesion en Windows.
# Arranca la bandeja y despues el gateway; cada uno no hace nada si ya esta en marcha. Con -Texts, la bandeja guarda
# los textos (start-inbox.ps1 -Texts); sin el, solo con quien, cuando y cuantos.
# Lo instala install-autostart.ps1 [-Texts] en %USERPROFILE%\.infinito\openclaw\runtime\scripts.
param([switch]$Texts)
$ErrorActionPreference = "Continue"
$logs = Join-Path $env:USERPROFILE ".infinito\openclaw\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs "autostart.log"
"$(Get-Date -Format s) arranque automatico (textos: $(if ($Texts) { "si" } else { "no" }))" | Add-Content $log
foreach ($script in @("start-inbox.ps1", "start-gateway.ps1")) {
    try {
        $arguments = if ($script -eq "start-inbox.ps1" -and $Texts) { @{ Texts = $true } } else { @{} }
        & (Join-Path $PSScriptRoot $script) @arguments 2>&1 | ForEach-Object { "$(Get-Date -Format s) $script $_" } |
            Add-Content $log
    } catch {
        "$(Get-Date -Format s) $script fallo: $($_.Exception.Message)" | Add-Content $log
    }
}
