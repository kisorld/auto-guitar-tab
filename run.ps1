param(
    [Parameter(Mandatory=$true, Position=0)]
    [string]$AudioPath,
    [switch]$Preview,
    [double]$PreviewSeconds = 60,
    [ValidateSet("auto", "lead", "guitar")]
    [string]$Mode = "auto",
    [switch]$SkipSeparation,
    [string]$Title = ""
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = "$Root\.venv-amt\Scripts\python.exe"

$ArgsList = @("$Root\pipeline.py", $AudioPath, "--mode", $Mode)
if ($Preview) {
    $ArgsList += "--preview"
    $ArgsList += "--preview-seconds"
    $ArgsList += "$PreviewSeconds"
}
if ($SkipSeparation) {
    $ArgsList += "--skip-separation"
}
if ($Title -ne "") {
    $ArgsList += "--title"
    $ArgsList += $Title
}

& $Py @ArgsList
