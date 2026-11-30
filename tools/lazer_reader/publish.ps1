$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Project = Join-Path $ScriptDir 'LazerReader.csproj'
$OutDir = Join-Path $ScriptDir 'dist\win-x64'

if (Test-Path $OutDir) {
    Remove-Item -Recurse -Force $OutDir
}

Write-Host "Publishing LazerReader (win-x64, self-contained, untrimmed) to $OutDir ..."
dotnet publish $Project `
    -c Release `
    -r win-x64 `
    --self-contained true `
    -p:PublishTrimmed=false `
    -o $OutDir

if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish failed with exit code $LASTEXITCODE"
}

$Exe = Join-Path $OutDir 'LazerReader.exe'
if (-not (Test-Path $Exe)) {
    throw "Expected published helper at $Exe"
}
Write-Host "Published: $Exe"
