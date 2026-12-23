param([switch]$DirectML)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Invoke-Checked {
    param([string]$Exe,[string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Exe (exit $LASTEXITCODE)" }
}
if (-not (Test-Path '.venv\Scripts\python.exe')) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        & py -3.11 -c "import sys" *> $null
        $has311 = ($LASTEXITCODE -eq 0)
        & py -3.12 -c "import sys" *> $null
        $has312 = ($LASTEXITCODE -eq 0)
        $ErrorActionPreference = $prevEap
        if ($has311) {
            Invoke-Checked 'py' @('-3.11','-m','venv','.venv')
        } elseif ($has312) {
            Invoke-Checked 'py' @('-3.12','-m','venv','.venv')
        } else {
            Invoke-Checked 'python' @('-m','venv','.venv')
        }
    } else {
        Invoke-Checked 'python' @('-m','venv','.venv')
    }
}
$Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
Invoke-Checked $Python @('-m','pip','install','-e','.')
if ($DirectML) {
    Invoke-Checked $Python @('-m','pip','install','onnx','numpy','onnxruntime-directml')
}
