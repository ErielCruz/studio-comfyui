param([string]$SshTarget,[string]$KeyPath=(Join-Path $env:USERPROFILE '.ssh\openrelay'),[ValidateSet('background','portrait-fast','portrait-quality','photo-preset-looks')][string[]]$Workflow=@())
$ErrorActionPreference='Stop'
if ((Split-Path -Leaf $PSScriptRoot) -ne 'comfy-image-workflows') { throw 'Keep the extracted repository folder named comfy-image-workflows, then run this helper again.' }
if (-not $SshTarget) { $SshTarget=Read-Host 'Paste the new pod SSH destination (user@ssh.run.openrelay.inc)' }
$SshTarget=$SshTarget -replace '^ssh\s+',''
if ($SshTarget -notmatch '^[A-Za-z0-9._-]+@[A-Za-z0-9.-]+$') { throw 'Enter only user@hostname.' }
if (-not (Test-Path -LiteralPath $KeyPath)) { throw "SSH key not found: $KeyPath" }
Write-Host 'Uploading the setup repository. Model weights are downloaded directly on the pod.'
& scp -i $KeyPath -o IdentitiesOnly=yes -r $PSScriptRoot "${SshTarget}:/workspace/"
if ($LASTEXITCODE -ne 0) { throw 'Repository upload failed.' }
$installCommand='bash /workspace/comfy-image-workflows/scripts/install.sh'
foreach ($item in $Workflow) { $installCommand += ' --workflow=' + $item }
& ssh -i $KeyPath -o IdentitiesOnly=yes -t $SshTarget $installCommand
if ($LASTEXITCODE -ne 0) { throw 'Installation stopped. Read the error above; rerunning resumes the setup.' }
@{SshTarget=$SshTarget;KeyPath=$KeyPath} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $PSScriptRoot '.connection.json')
Write-Host 'Installation finished. Run Open-Studio.cmd to connect your browser.'
