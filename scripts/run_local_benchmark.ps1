param(
    [string]$DicomDir = "data\dicom",
    [string]$OutDir = "results",
    [string]$Provider = "DmlExecutionProvider"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    throw "Python-Umgebung nicht gefunden: $PythonExe"
}

Push-Location $RepoRoot
try {
    & $PythonExe -m mrtlab.benchmark `
        --dicom-dir $DicomDir `
        --out-dir $OutDir `
        --provider $Provider
}
finally {
    Pop-Location
}
