# INFINITO x OpenClaw (OC-02): vincula WhatsApp al gateway piloto con el codigo QR como imagen.
# Requiere el gateway en marcha (start-gateway.ps1). Abre en el navegador una pagina local (solo 127.0.0.1:18791):
# pulsa "Mostrar codigo QR" y escanealo en WhatsApp > Ajustes > Dispositivos vinculados > Vincular un dispositivo.
# No se usa "openclaw channels login": su QR en la terminal no se puede escanear con fiabilidad.
# Desvincular: en el movil, Dispositivos vinculados > cerrar la sesion de este dispositivo.
$ErrorActionPreference = "Stop"
if (-not (Get-NetTCPConnection -LocalPort 18789 -State Listen -ErrorAction SilentlyContinue)) {
    throw "El gateway no esta en marcha: arrancalo con start-gateway.ps1 y espera a 'ready' en logs\gateway.log."
}
$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) { throw "No encuentro python en el PATH." }
& $python (Join-Path $PSScriptRoot "link_whatsapp_qr.py") @args
