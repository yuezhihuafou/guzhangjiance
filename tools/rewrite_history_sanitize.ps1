param(
    [string]$RemoteName = "origin",
    [switch]$SkipForcePush
)

$ErrorActionPreference = "Stop"

function Step($msg) {
    Write-Host ""
    Write-Host "==> $msg" -ForegroundColor Cyan
}

Step "Verifying repository root"
$scriptFile = $MyInvocation.MyCommand.Path
if (-not $scriptFile) {
    throw "Unable to resolve script path."
}
$scriptDir = [System.IO.Path]::GetDirectoryName($scriptFile)
if (-not $scriptDir) {
    throw "Unable to resolve script directory."
}
$repoRoot = ([System.IO.DirectoryInfo]$scriptDir).Parent.FullName
if (-not $repoRoot) {
    throw "Unable to resolve repository root."
}
Set-Location $repoRoot

Step "Checking git-filter-repo availability"
$null = Get-Command git-filter-repo -ErrorAction Stop

Step "Showing current branch and remote"
git branch --show-current
git remote -v

Step "Safety warning"
Write-Host "This will rewrite local git history and requires force-push." -ForegroundColor Yellow
Write-Host "All collaborators and remote workspaces must resync after this." -ForegroundColor Yellow

Step "Writing backup bundle"
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$backupDir = [System.IO.Path]::Combine($repoRoot, "_local_archive", "history_rewrite_backup")
New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
$bundlePath = [System.IO.Path]::Combine($backupDir, "pre_sanitize_$timestamp.bundle")
git bundle create $bundlePath --all
Write-Host "Backup bundle: $bundlePath"

Step "Removing high-risk files from entire history"
git filter-repo --force --invert-paths `
  --path AGENTS.md `
  --path auth_example.json `
  --path run_convert_xjtu_10.bat

Step "Replacing sensitive strings across history"
$replaceRules = [System.IO.Path]::Combine($scriptDir, "history_rewrite_replace_rules.txt")
git filter-repo --force --replace-text $replaceRules

Step "Expiring reflogs and running aggressive gc"
git reflog expire --expire=now --all
git gc --prune=now --aggressive

if (-not $SkipForcePush) {
    Step "Force pushing all branches"
    git push $RemoteName --force --all

    Step "Force pushing all tags"
    git push $RemoteName --force --tags
}

Step "Done"
Write-Host "History rewrite completed."
Write-Host "Next: reclone or hard-reset every remote/local workspace that used the old history." -ForegroundColor Green
