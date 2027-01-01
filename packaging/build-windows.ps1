# Execute this script with a clean 64-bit Python 3.12 virtual environment.
# Install the project dependencies and pyinstaller first.
param(
    [string]$Python = "python",
    [string]$Destination = (Join-Path $PSScriptRoot "..\dist")
)
$ErrorActionPreference = "Stop"
$Destination = [IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath (Join-Path $Destination "StarWeave")) {
    throw "Choose a new destination. A StarWeave folder already exists here."
}
$buildRoot = Join-Path ([IO.Path]::GetTempPath()) ("StarWeave-build-" + [Guid]::NewGuid().ToString('N'))
& $Python -B -m PyInstaller --workpath $buildRoot --distpath $Destination (Join-Path $PSScriptRoot "StarWeave.spec")
if ($LASTEXITCODE -ne 0) { throw "Windows build failed." }
$result = Join-Path $buildRoot "validation.json"
$exe = Join-Path $Destination "StarWeave\StarWeave.exe"
$check = Start-Process -FilePath $exe -ArgumentList @("--self-test", ('"' + $result + '"')) -WindowStyle Hidden -Wait -PassThru
if ($check.ExitCode -ne 0 -or !(Test-Path -LiteralPath $result)) {
    throw "Frozen application failed its startup check. Check $buildRoot"
}
Get-Content -LiteralPath $result -Encoding UTF8
Write-Output "Keep the entire folder together: $(Split-Path -Parent $exe)"
