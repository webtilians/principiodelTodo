# INFINITO x OpenClaw (OC-02): para la bandeja local que arranco start-inbox.ps1 (y solo esa).
# Lo que ya esta en la bandeja se queda: INFINITO Desktop lo recoge cuando vuelva a estar en marcha.
$base = Join-Path $env:USERPROFILE ".infinito\openclaw"
$pidFile = Join-Path $base "inbox.pid"
if (-not (Test-Path $pidFile)) { Write-Output "No hay bandeja arrancada por start-inbox.ps1."; exit 0 }
$process = Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue
if ($process -and $process.ProcessName -like "python*") {
    Stop-Process -Id $process.Id -Confirm:$false
    Write-Output "Bandeja parada (PID $($process.Id))."
} else {
    Write-Output "El PID guardado ya no es la bandeja; no se para nada."
}
Remove-Item $pidFile -ErrorAction SilentlyContinue
