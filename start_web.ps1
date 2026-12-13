param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8000,
    [switch]$NoBrowser
)
$ErrorActionPreference = "Stop"
$python = "$PSScriptRoot\.venv-amt\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) { throw "Run setup.ps1 first or double-click start.cmd." }
$arguments = @("$PSScriptRoot\scripts\serve.py", "--port", $Port)
if (-not $NoBrowser) { $arguments += "--open" }
& $python -X utf8 @arguments
if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 130) { throw "Server startup failed. See the message above." }
