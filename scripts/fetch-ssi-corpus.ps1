[CmdletBinding()]
param(
    [string]$Repository = 'https://github.com/jyviko/ssi-corpus.git',
    [string]$Destination = (Join-Path $PSScriptRoot '..\truck-craft-bench\corpus\ssi-corpus')
)

$resolvedDestination = [System.IO.Path]::GetFullPath($Destination)
$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$repositoryPrefix = $repositoryRoot.TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
if (-not $resolvedDestination.StartsWith($repositoryPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Destination must stay inside the repository: $resolvedDestination"
}

if (Test-Path -LiteralPath (Join-Path $resolvedDestination '.git')) {
    git -C $resolvedDestination pull --ff-only
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not fast-forward the existing SSI corpus checkout.'
    }
} elseif (Test-Path -LiteralPath $resolvedDestination) {
    throw "Destination exists but is not a git checkout: $resolvedDestination"
} else {
    $parent = Split-Path -Parent $resolvedDestination
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
    git clone --depth 1 $Repository $resolvedDestination
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not clone jyviko/ssi-corpus.'
    }
}

$readme = Join-Path $resolvedDestination 'README.md'
if (-not (Test-Path -LiteralPath $readme)) {
    throw 'The fetched checkout is missing README.md and its corpus attribution.'
}
Write-Output "SSI corpus is available at $resolvedDestination"
Write-Output 'The upstream README, MIT/Apache license files, and Yang-Jia-Yan CC-BY source notes remain in the checkout.'
