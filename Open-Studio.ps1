param([string]$SshTarget,[string]$KeyPath=(Join-Path $env:USERPROFILE '.ssh\openrelay'),[int]$LocalPort=8188)
$ErrorActionPreference='Stop'
$repoRoot=$PSScriptRoot
$saved=Join-Path $repoRoot '.connection.json'
if (Test-Path -LiteralPath $saved) {
 $connectionInfo=Get-Content -LiteralPath $saved -Raw | ConvertFrom-Json
 if (-not $SshTarget) { $SshTarget=$connectionInfo.SshTarget }
 if (-not $PSBoundParameters.ContainsKey('KeyPath') -and $connectionInfo.KeyPath) { $KeyPath=$connectionInfo.KeyPath }
}
if (-not $SshTarget) { $SshTarget=Read-Host 'Paste the new pod SSH destination (user@ssh.run.openrelay.inc)' }
$SshTarget=$SshTarget -replace '^ssh\s+',''
if ($SshTarget -notmatch '^[A-Za-z0-9._-]+@[A-Za-z0-9.-]+$') { throw 'Enter only user@hostname.' }
if (-not (Test-Path -LiteralPath $KeyPath)) { throw "SSH key not found: $KeyPath" }
Write-Host "Open http://127.0.0.1:$LocalPort/ after the server reports Ready. Keep this window open."
& ssh -i $KeyPath -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -L "127.0.0.1:${LocalPort}:127.0.0.1:8188" -t $SshTarget 'bash /workspace/comfy-image-workflows/scripts/start.sh && exec bash'
if ($LASTEXITCODE -ne 0) { throw 'SSH stopped. Check the pod destination, attached key, and whether the local port is already in use.' }
