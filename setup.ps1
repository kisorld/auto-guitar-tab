param(
    [switch]$Dev,
    [switch]$SkipModel,
    [switch]$UsePip
)
$ErrorActionPreference = "Stop"
$arguments = @("$PSScriptRoot\scripts\bootstrap.py")
if ($Dev) { $arguments += "--dev" }
if ($SkipModel) { $arguments += "--skip-model" }
if ($UsePip) { $arguments += "--pip" }
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.11 -X utf8 @arguments
} else {
    & python -X utf8 @arguments
}
if ($LASTEXITCODE -ne 0) { throw "Setup failed. Please check Python 3.11 and the error above." }
