param(
    [Parameter(Mandatory=$true, Position=0)]
    [string]$AudioPath,
    [switch]$Preview,
    [double]$PreviewSeconds = 60,
    [ValidateSet("auto", "lead", "guitar")]
    [string]$Mode = "auto",
    [switch]$SkipSeparation,
    [string]$Title = "",
    [ValidateSet("singable", "follow", "pattern")]
    [string]$ArrangementMode
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = "$Root\.venv-amt\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Py)) { throw "Run setup.ps1 first." }

$ArgsList = @("$Root\pipeline.py", $AudioPath, "--mode", $Mode)
if ($ArrangementMode) {
    $ArgsList += "--arrangement-mode"
    $ArgsList += $ArrangementMode.ToLowerInvariant()
}
if ($Preview) {
    $ArgsList += "--preview"
    $ArgsList += "--preview-seconds"
    $ArgsList += $PreviewSeconds.ToString([cultureinfo]::InvariantCulture)
}
if ($SkipSeparation) {
    $ArgsList += "--skip-separation"
}
if ($Title -ne "") {
    $ArgsList += "--title"
    $ArgsList += $Title
}

& $Py -X utf8 @ArgsList
if ($LASTEXITCODE -ne 0) { throw "Transcription failed with exit code $LASTEXITCODE." }
