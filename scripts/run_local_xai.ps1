param(
    [string]$DicomDir = "data\dicom",
    [string]$OutDir = "results",
    [string]$Provider = "DmlExecutionProvider",
    [string[]]$Classes = @("ACL", "Medial Meniscus", "Lateral Meniscus"),
    [int]$TopKSlices = 2,
    [switch]$GradCam
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    throw "Python-Umgebung nicht gefunden: $PythonExe"
}

Push-Location $RepoRoot
try {
    $ResolvedClasses = @($Classes | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
    if ($ResolvedClasses.Count -eq 0) {
        throw "Mindestens eine Zielklasse angeben (z. B. Fracture, Contusion oder all)."
    }

    $ArgsList = @(
        "-m", "mrtlab.xai",
        "--dicom-dir", $DicomDir,
        "--out-dir", $OutDir,
        "--provider", $Provider,
        "--top-k-slices", $TopKSlices,
        "--classes"
    ) + $ResolvedClasses

    if ($GradCam) {
        $ArgsList += "--grad-cam"
    }

    & $PythonExe @ArgsList
}
finally {
    Pop-Location
}
