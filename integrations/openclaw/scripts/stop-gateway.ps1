# INFINITO x OpenClaw: para el gateway piloto que arranco start-gateway.ps1 (y solo ese).
$base = Join-Path $env:USERPROFILE ".infinito\openclaw"
$pidFile = Join-Path $base "gateway.pid"
if (-not (Test-Path $pidFile)) { Write-Output "No hay gateway arrancado por start-gateway.ps1."; exit 0 }
$process = Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue
if ($process -and $process.ProcessName -eq "node") {
    Stop-Process -Id $process.Id -Confirm:$false
    Write-Output "Gateway parado (PID $($process.Id))."
} else {
    Write-Output "El PID guardado ya no es el gateway; no se para nada."
}
Remove-Item $pidFile -ErrorAction SilentlyContinue
