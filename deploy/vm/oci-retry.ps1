<#
Keep asking Oracle for an Always Free Ampere (A1) instance until one is free.

    .\deploy\vm\oci-retry.ps1                       # 2 OCPU / 12 GB, every 5 minutes
    .\deploy\vm\oci-retry.ps1 -Ocpus 1 -MemoryGb 6  # smaller, fits more often

Needs the OCI CLI (here: $HOME\oci-cli) and an API key in $HOME\.oci\config
(console: Profile -> User settings -> API keys -> Add API key).
SSH uses the public half of $HOME\.ssh\oracle.key (derived with ssh-keygen).
Finds the tenancy, availability domain, newest Ubuntu 24.04 arm64 image and a public
subnet by itself; creates a VCN with internet access if there is no public subnet.
Stops as soon as an instance is created and prints its public IP.
#>
param(
    [int] $Ocpus = 2,
    [int] $MemoryGb = 12,
    [int] $EveryMinutes = 5,
    [string] $Name = "propscout",
    [string] $Key = "$HOME\.ssh\oracle.key",
    [string] $Oci = "$HOME\oci-cli\Scripts\oci.exe"
)
$ErrorActionPreference = "Stop"
$env:OCI_CLI_SUPPRESS_FILE_PERMISSIONS_WARNING = "True"

function Invoke-Oci {
    # The CLI writes warnings (e.g. pagination) to stderr; under "Stop" PowerShell 5.1
    # would turn those into terminating errors, so split stderr from JSON and judge by exit code.
    $ErrorActionPreference = "Continue"
    $out = & $Oci @args --output json 2>&1
    $code = $LASTEXITCODE
    $json = ($out | Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] }) | Out-String
    $err = ($out | Where-Object { $_ -is [System.Management.Automation.ErrorRecord] }) | Out-String
    if ($code -ne 0) { throw ($err + $json) }
    if ($json.Trim()) { $json | ConvertFrom-Json } else { $null }
}

# --- what to launch -----------------------------------------------------------
$cfg = Get-Content "$HOME\.oci\config" -Raw
$tenancy = [regex]::Match($cfg, '(?m)^tenancy\s*=\s*(\S+)').Groups[1].Value
if (-not $tenancy) { throw "no tenancy in $HOME\.oci\config; add the API key's config snippet there" }

$existing = (Invoke-Oci compute instance list -c $tenancy --display-name $Name --all).data |
    Where-Object { $_.'lifecycle-state' -notin @("TERMINATED", "TERMINATING") }
if ($existing) { Write-Host "An instance named '$Name' already exists ($($existing[0].'lifecycle-state'))."; exit 0 }

$ad = (Invoke-Oci iam availability-domain list -c $tenancy).data[0].name
$image = (Invoke-Oci compute image list -c $tenancy --operating-system "Canonical Ubuntu" `
    --operating-system-version "24.04" --shape VM.Standard.A1.Flex --sort-by TIMECREATED --sort-order DESC --limit 1).data[0]
Write-Host "AD: $ad`nImage: $($image.'display-name')"

$subnet = (Invoke-Oci network subnet list -c $tenancy --all).data |
    Where-Object { -not $_.'prohibit-public-ip-on-vnic' -and $_.'lifecycle-state' -eq "AVAILABLE" } | Select-Object -First 1
if (-not $subnet) {
    Write-Host "No public subnet; creating a VCN with internet access..."
    $vcn = (Invoke-Oci network vcn create -c $tenancy --cidr-blocks '["10.0.0.0/16"]' --display-name "$Name-vcn" --wait-for-state AVAILABLE).data
    $igw = (Invoke-Oci network internet-gateway create -c $tenancy --vcn-id $vcn.id --is-enabled true --display-name "$Name-igw" --wait-for-state AVAILABLE).data
    $rules = "[{`"destination`":`"0.0.0.0/0`",`"destinationType`":`"CIDR_BLOCK`",`"networkEntityId`":`"$($igw.id)`"}]"
    Invoke-Oci network route-table update --rt-id $vcn.'default-route-table-id' --route-rules $rules --force | Out-Null
    $subnet = (Invoke-Oci network subnet create -c $tenancy --vcn-id $vcn.id --cidr-block "10.0.0.0/24" `
        --display-name "$Name-subnet" --wait-for-state AVAILABLE).data
}
Write-Host "Subnet: $($subnet.'display-name')"

# OCI wants the public key; derive it from the private key the console gave you.
$pub = Join-Path $env:TEMP "oracle-key.pub"
ssh-keygen -y -f $Key | Set-Content -Encoding ascii $pub
if ($LASTEXITCODE -ne 0) { throw "couldn't read $Key (if it says UNPROTECTED, fix its permissions with icacls)" }

$shapeCfg = Join-Path $env:TEMP "a1-shape.json"
"{`"ocpus`": $Ocpus, `"memoryInGBs`": $MemoryGb}" | Set-Content -Encoding ascii $shapeCfg

# --- retry loop -----------------------------------------------------------------
$try = 0
while ($true) {
    $try++
    Write-Host ("[{0:HH:mm}] try {1}: {2} OCPU / {3} GB ... " -f (Get-Date), $try, $Ocpus, $MemoryGb) -NoNewline
    try {
        $inst = (Invoke-Oci compute instance launch -c $tenancy --availability-domain $ad `
            --shape VM.Standard.A1.Flex --shape-config "file://$shapeCfg" --image-id $image.id `
            --subnet-id $subnet.id --assign-public-ip true --display-name $Name `
            --boot-volume-size-in-gbs 50 --ssh-authorized-keys-file $pub `
            --wait-for-state RUNNING --max-wait-seconds 900).data
        $vnic = (Invoke-Oci compute instance list-vnics --instance-id $inst.id).data[0]
        Write-Host "created!" -ForegroundColor Green
        Write-Host "Public IP: $($vnic.'public-ip')"
        Write-Host "Next: .\deploy\vm\migrate.ps1 -Server ubuntu@$($vnic.'public-ip') -Key $Key -CheckOnly"
        break
    } catch {
        $msg = "$_"
        if ($msg -match "Out of host capacity|Out of capacity|InternalError|TooManyRequests|LimitExceeded") {
            Write-Host ($Matches[0])
            Start-Sleep -Seconds ($EveryMinutes * 60)
        } else {
            Write-Host "unexpected error, stopping:" -ForegroundColor Red
            Write-Host $msg
            exit 1
        }
    }
}
