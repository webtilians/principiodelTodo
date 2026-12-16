# INFINITO x OpenClaw (OC-02): quita el arranque automatico (la tarea "INFINITO OpenClaw" y la copia en runtime).
# No para lo que este en marcha: para eso, stop-gateway.ps1 y stop-inbox.ps1.
$ErrorActionPreference = "Stop"
$TaskName = "INFINITO OpenClaw"
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Tarea '$TaskName' quitada."
} else {
    Write-Output "No habia tarea '$TaskName'."
}
$runtime = Join-Path $env:USERPROFILE ".infinito\openclaw\runtime"
if (Test-Path $runtime) { Remove-Item -Recurse -Force $runtime; Write-Output "Copia $runtime borrada." }
