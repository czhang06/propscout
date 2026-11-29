<#
Open the live dashboard from the VM: start an SSH tunnel (hidden) if one isn't up yet,
then open http://localhost:8080. The tunnel keeps running in the background; closing
the browser doesn't stop it, and running this again reuses it.
#>
param(
    [string] $Server = "ubuntu@40.233.108.23",
    [string] $Key = "$HOME\.ssh\oracle.key",
    [int] $Port = 8080
)

function Test-Port([int] $p) {
    $c = New-Object Net.Sockets.TcpClient
    try { $c.Connect("127.0.0.1", $p); $true } catch { $false } finally { $c.Close() }
}

if (-not (Test-Port $Port)) {
    Start-Process ssh -WindowStyle Hidden -ArgumentList @(
        "-i", $Key, "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30",
        "-o", "StrictHostKeyChecking=accept-new", "-L", "${Port}:127.0.0.1:8080", $Server)
    $deadline = (Get-Date).AddSeconds(20)
    while (-not (Test-Port $Port)) {
        if ((Get-Date) -gt $deadline) {
            Add-Type -AssemblyName PresentationFramework
            [System.Windows.MessageBox]::Show("Couldn't reach the PropScout server over SSH.", "PropScout") | Out-Null
            exit 1
        }
        Start-Sleep -Milliseconds 300
    }
}
Start-Process "http://localhost:$Port"
