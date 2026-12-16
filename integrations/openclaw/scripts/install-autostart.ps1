# INFINITO x OpenClaw (OC-02): arranque automatico de la bandeja y del gateway al iniciar sesion en Windows.
# Copia los scripts y el codigo de infinito3 a %USERPROFILE%\.infinito\openclaw\runtime (una carpeta estable, para no
# depender de un checkout o worktree) y registra la tarea "INFINITO OpenClaw" de tu usuario: al iniciar sesion, con un
# minuto de espera, sin privilegios elevados y solo mientras la sesion esta abierta. Vuelve a ejecutarlo para
# actualizar la copia. Quitarlo: uninstall-autostart.ps1.
# Con -Texts, la bandeja que arranca la tarea guarda los textos de los mensajes (start-inbox.ps1 -Texts); el colector
# tiene que tener tambien "texts": true en su config de openclaw.json, y Desktop chat_text. Sin -Texts, no los guarda.
# Ejecutalo desde una terminal normal de Windows (ver la cabecera de start-gateway.ps1).
param([switch]$Texts)
$ErrorActionPreference = "Stop"
$TaskName = "INFINITO OpenClaw"
$base = Join-Path $env:USERPROFILE ".infinito\openclaw"
$runtime = Join-Path $base "runtime"
$repoSrc = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\src\infinito3")).Path

foreach ($need in @((Join-Path $base "gateway.token"), (Join-Path $base "collector.token"), (Join-Path $base "state\openclaw.json"))) {
    if (-not (Test-Path $need)) { throw "Falta $($need): instala antes el gateway (OC-01) y el colector (OC-02)." }
}
New-Item -ItemType Directory -Force (Join-Path $runtime "scripts"), (Join-Path $runtime "src") | Out-Null
$target = Join-Path $runtime "src\infinito3"
if (Test-Path $target) { Remove-Item -Recurse -Force $target }
Copy-Item -Recurse $repoSrc $target
Get-ChildItem -Recurse -Directory $target -Filter "__pycache__" | Remove-Item -Recurse -Force
foreach ($script in @("autostart.ps1", "start-inbox.ps1", "stop-inbox.ps1", "start-gateway.ps1", "stop-gateway.ps1")) {
    Copy-Item -Force (Join-Path $PSScriptRoot $script) (Join-Path $runtime "scripts\$script")
}
$commit = (git -C $PSScriptRoot rev-parse --short HEAD 2>$null)
"copiado $(Get-Date -Format s) desde $PSScriptRoot $commit" | Set-Content (Join-Path $runtime "VERSION.txt")

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument ("-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$runtime\scripts\autostart.ps1`"" +
               $(if ($Texts) { " -Texts" } else { "" }))
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$trigger.Delay = "PT1M"
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings `
    -Description "INFINITO: bandeja del colector y gateway OpenClaw (WhatsApp pasivo), solo en 127.0.0.1." -Force | Out-Null
$task = Get-ScheduledTask -TaskName $TaskName
Write-Output "Tarea '$TaskName' registrada ($($task.State)); copia en $runtime ($commit); textos: $(if ($Texts) { "si" } else { "no" })."
