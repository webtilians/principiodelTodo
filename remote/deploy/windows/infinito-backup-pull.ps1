<#
Keeps a copy of an INFINITO server's sealed memories on this computer, so they survive losing the server.
Nobody can read them without each person's password. Run it once with -Install to leave it scheduled:

    powershell -ExecutionPolicy Bypass -File infinito-backup-pull.ps1 -Server root@1.2.3.4 -Install

It then runs every day and at each sign-in, brings the copies this computer does not have, checks each
one, and keeps the newest 30. It writes pull.log in the folder, and warns on screen if the newest copy is
over 3 days old, because a backup that stopped working in silence is the one that fails when needed.

It ends with 0 when every copy came and passed the check, 1 when this run failed (the server did not
answer, a copy did not come or came damaged), and 2 when it ran but the newest copy is too old, so the
scheduled task's last result says what happened. A copy that fails the check is deleted, never kept as .part.
#>
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [string]$Key = "$env:USERPROFILE\.ssh\lain_vps",
    [string]$Folder = "$env:USERPROFILE\.infinito\copias-servidor",
    [string]$RemoteFolder = '/var/lib/infinito-remote-backups',
    [string]$Checker = "$env:USERPROFILE\.infinito\venv\Scripts\infinito-remote.exe",
    [int]$Keep = 30,
    [int]$WarnAfterDays = 3,
    # The programs it runs; the tests put stand-ins here (tests/test_backup_pull_v3.py).
    [string]$Ssh = 'ssh.exe',
    [string]$Scp = 'scp.exe',
    [string]$Notify = 'msg.exe',
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
$taskName = 'INFINITO copias de seguridad'

if ($Install) {
    $home_ = "$env:USERPROFILE\.infinito"
    New-Item -ItemType Directory -Force -Path $home_ | Out-Null
    $installed = Join-Path $home_ 'infinito-backup-pull.ps1'
    if ($PSCommandPath -ne $installed) { Copy-Item -Force -LiteralPath $PSCommandPath -Destination $installed }
    $arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$installed`" -Server $Server -Key `"$Key`" -Folder `"$Folder`""
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $arguments
    $triggers = @((New-ScheduledTaskTrigger -Daily -At '21:00'), (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME))
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Settings $settings -Force | Out-Null
    Write-Output "Scheduled '$taskName': every day at 21:00 and at each sign-in. Copies go to $Folder."
    return
}

New-Item -ItemType Directory -Force -Path $Folder | Out-Null
$log = Join-Path $Folder 'pull.log'
function Write-Log([string]$Text) {
    Add-Content -LiteralPath $log -Value "$((Get-Date).ToString('yyyy-MM-dd HH:mm')) $Text" -Encoding UTF8
}

function Invoke-Native([string]$Program, [string[]]$Arguments) {
    <# Runs a program and judges it by its exit code alone. In Windows PowerShell 5.1, with
       $ErrorActionPreference = 'Stop', a line on a program's stderr becomes a terminating error before its exit
       code can be read: a copy the checker refused stayed as .part and the task ended with 0 (01/12/2026). #>
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $global:LASTEXITCODE = -1  # a program that could not even start leaves it so, and that is a failure
    try {
        $said = @(& $Program @Arguments 2>&1)
        $code = $global:LASTEXITCODE
    } catch {
        $said, $code = @($_), -1
    } finally {
        $ErrorActionPreference = $previous
    }
    $out, $err = @(), @()
    foreach ($item in $said) {
        if ($item -is [System.Management.Automation.ErrorRecord]) {
            $line = "$item".Trim()
            if ($line) { $err += $line }
        } else {
            $out += "$item"
        }
    }
    [pscustomobject]@{ Code = $code; Out = $out; Err = $err }
}

function Get-Reason($Run) {
    <# The last thing a program said, for the log, in one short line. #>
    $last = @($Run.Err + $Run.Out | Where-Object { "$_".Trim() }) | Select-Object -Last 1
    if (-not $last) { return "exit code $($Run.Code)" }
    $line = ("$last" -replace '\s+', ' ').Trim()
    if ($line.Length -gt 160) { $line = $line.Substring(0, 160) }
    return $line
}

$pattern = '^infinito-\d{8}-\d{6}\.tar\.gz$'
# Not $ssh: PowerShell's names ignore case, and $Ssh is the program.
$sshOptions = @('-i', $Key, '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20')
$exitCode = 0

try {
    # A .part is a copy that never finished: a run cut short, or an older version of this script. It goes.
    Get-ChildItem -LiteralPath $Folder -File -Filter '*.part' -ErrorAction SilentlyContinue | Remove-Item -Force
    $listing = Invoke-Native $Ssh ($sshOptions + @($Server, "ls -1 $RemoteFolder"))
    if ($listing.Code -ne 0) { throw "the server did not answer ($(Get-Reason $listing))" }
    $brought = 0
    foreach ($name in ($listing.Out | ForEach-Object { $_.Trim() } | Where-Object { $_ -match $pattern })) {
        $target = Join-Path $Folder $name
        if (Test-Path -LiteralPath $target) { continue }
        $partial = "$target.part"
        $copy = Invoke-Native $Scp (@('-q') + $sshOptions + @("${Server}:$RemoteFolder/$name", $partial))
        if ($copy.Code -ne 0) {
            Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
            throw "could not bring $name ($(Get-Reason $copy))"
        }
        if (Test-Path -LiteralPath $Checker) {
            $check = Invoke-Native $Checker @('verify-backup', $partial)
            if ($check.Code -ne 0) {
                Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
                throw "$name came damaged ($(Get-Reason $check))"
            }
        }
        Move-Item -LiteralPath $partial -Destination $target -Force
        $brought++
    }
    $copies = @(Get-ChildItem -LiteralPath $Folder -File | Where-Object { $_.Name -match $pattern } | Sort-Object Name)
    if ($copies.Count -gt $Keep) { $copies[0..($copies.Count - $Keep - 1)] | Remove-Item -Force }
    Write-Log "ok: $brought new, $([Math]::Min($copies.Count, $Keep)) kept"
} catch {
    Write-Log "FAILED: $_"
    $exitCode = 1
}

$newest = Get-ChildItem -LiteralPath $Folder -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match $pattern } | Sort-Object Name | Select-Object -Last 1
$made = if ($newest) { [datetime]::ParseExact($newest.Name.Substring(9, 15), 'yyyyMMdd-HHmmss', $null) } else { $null }
if (-not $made -or ((Get-Date).ToUniversalTime() - $made).TotalDays -gt $WarnAfterDays) {
    $warning = "INFINITO: tu copia de seguridad mas reciente tiene mas de $WarnAfterDays dias. Mira $log"
    Write-Log $warning
    Invoke-Native $Notify @($env:USERNAME, $warning) | Out-Null
    if ($exitCode -eq 0) { $exitCode = 2 }
}
exit $exitCode
