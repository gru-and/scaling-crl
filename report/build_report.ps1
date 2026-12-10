<#
.SYNOPSIS
    Compile the report with Tectonic on Windows.

.DESCRIPTION
    Builds main.tex into build\main.pdf (log in build\main.log).
    This only runs LaTeX: it does not re-fetch the wandb data or regenerate
    the figures and tables. Use update_report.sh on Linux for that.

.PARAMETER Open
    Open the PDF after a successful build.

.EXAMPLE
    .\build_report.ps1
    .\build_report.ps1 -Open
#>
[CmdletBinding()]
param(
    [switch]$Open
)

$ErrorActionPreference = 'Stop'

# Prefer tectonic from PATH, fall back to the default install folder.
$tectonic = (Get-Command tectonic -ErrorAction SilentlyContinue).Source
if (-not $tectonic) {
    $fallback = Join-Path $env:LOCALAPPDATA 'Programs\tectonic\tectonic.exe'
    if (Test-Path $fallback) {
        $tectonic = $fallback
    } else {
        throw 'Tectonic not found. Get it from https://github.com/tectonic-typesetting/tectonic/releases and add it to PATH.'
    }
}

Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Force -Path build | Out-Null
    & $tectonic --keep-logs --outdir build main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "Tectonic failed with exit code $LASTEXITCODE (see build\main.log)."
    }

    $pdf = Join-Path $PSScriptRoot 'build\main.pdf'
    Write-Host "PDF: $pdf"
    if ($Open) {
        Invoke-Item $pdf
    }
}
finally {
    Pop-Location
}
