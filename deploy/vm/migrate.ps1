<#
Move PropScout's schedule from this PC to a Linux VM (deploy/vm/setup.sh).

    .\deploy\vm\migrate.ps1 -Server ubuntu@<vm-ip> -Key $HOME\.ssh\oracle.key -CheckOnly
    .\deploy\vm\migrate.ps1 -Server ubuntu@<vm-ip> -Key $HOME\.ssh\oracle.key

1. Copies setup.sh and runs its connectivity check on the VM. If the check fails, stop
   here: nothing on this PC has changed.
2. Disables the "PropScout Tick" scheduled task (two schedulers would spend the free API
   quotas twice and fork the bankroll) and waits for a running tick to finish.
3. Packs data\ (DuckDB, models, checkpoints, caches), uploads it with .env over SSH, and
   runs `setup.sh install` on the VM, which imports both and starts the 10-minute timer.

To go back to the PC: stop the VM's timer (sudo systemctl disable --now propscout-tick.timer),
copy the VM's /var/lib/propscout/data back, then Enable-ScheduledTask -TaskName "PropScout Tick".
#>
param(
    [Parameter(Mandatory)] [string] $Server,
    [Parameter(Mandatory)] [string] $Key,
    [switch] $CheckOnly
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$Task = "PropScout Tick"
$Ssh = @("-i", $Key, "-o", "StrictHostKeyChecking=accept-new")

function Invoke-Native([string] $What, [scriptblock] $Cmd) {
    & $Cmd
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}

# 1. setup.sh with LF line endings, then the check
$sh = Join-Path $env:TEMP "propscout-setup.sh"
$text = [IO.File]::ReadAllText("$PSScriptRoot\setup.sh") -replace "`r`n", "`n"
[IO.File]::WriteAllText($sh, $text, (New-Object Text.UTF8Encoding $false))
Invoke-Native "upload setup.sh" { scp @Ssh $sh "${Server}:setup.sh" }
Remove-Item $sh
ssh @Ssh $Server "bash ~/setup.sh check"
if ($LASTEXITCODE -ne 0) { Write-Host "`nThe VM failed the check; nothing was changed on this PC." -ForegroundColor Red; exit 1 }
if ($CheckOnly) { exit 0 }

# 2. stop the PC's scheduler
$t = Get-ScheduledTask -TaskName $Task -ErrorAction SilentlyContinue
if ($t) {
    Disable-ScheduledTask -TaskName $Task | Out-Null
    Write-Host "Disabled the '$Task' scheduled task."
    $deadline = (Get-Date).AddMinutes(30)
    while ((Get-ScheduledTask -TaskName $Task).State -eq "Running") {
        if ((Get-Date) -gt $deadline) { throw "a tick has run for 30+ minutes; wait for it, then rerun" }
        Write-Host "waiting for the running tick to finish..."; Start-Sleep -Seconds 15
    }
}
Write-Host "To undo: Enable-ScheduledTask -TaskName '$Task'" -ForegroundColor Yellow

# 3. pack, upload, install
$tgz = Join-Path $env:TEMP "propscout-data.tgz"
Write-Host "Packing data\ ..."
Invoke-Native "tar" { & "$env:SystemRoot\System32\tar.exe" -czf $tgz -C "$Repo\data" . }
Write-Host ("Uploading {0:N0} MB ..." -f ((Get-Item $tgz).Length / 1MB))
Invoke-Native "upload data" { scp @Ssh $tgz "${Server}:propscout-data.tgz" }
Invoke-Native "upload keys" { scp @Ssh "$Repo\.env" "${Server}:propscout.env" }
Remove-Item $tgz
Invoke-Native "install on the VM" { ssh -t @Ssh $Server "sudo bash ~/setup.sh install" }

Write-Host "`nPropScout now runs on the VM. Dashboard, through an SSH tunnel:" -ForegroundColor Green
Write-Host "  ssh -i $Key -N -L 8080:127.0.0.1:8080 $Server    then open http://localhost:8080"
Write-Host "Status:  ssh -i $Key $Server 'bash ~/setup.sh status'"
