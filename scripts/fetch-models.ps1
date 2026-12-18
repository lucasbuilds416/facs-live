# Downloads LibreFace 2.0's ONNX models from its official NuGet package into .\models
# (about 90 MB). The MediaPipe face models are already in the repo.
#
#   powershell -ExecutionPolicy Bypass -File scripts\fetch-models.ps1
#
# LibreFace is (c) University of Southern California, USC research licence:
# educational, research and non-profit use only. See models\README.md.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$models = Join-Path $root "models"
$url = "https://api.nuget.org/v3-flatcontainer/libreface/2.0.0/libreface.2.0.0.nupkg"
$sha = "d4bde57213078f4e0f3fda2029e2cd5a340beccfac90a2676686c7b625ac0a53"
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "libreface.2.0.0.zip"

Write-Host "Downloading LibreFace 2.0.0 from nuget.org ..."
Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
$got = (Get-FileHash -Algorithm SHA256 $tmp).Hash.ToLower()
if ($got -ne $sha) { throw "Checksum mismatch: expected $sha, got $got" }

$out = Join-Path ([System.IO.Path]::GetTempPath()) "libreface-2.0.0"
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
Expand-Archive -Path $tmp -DestinationPath $out
New-Item -ItemType Directory -Force -Path $models | Out-Null
Copy-Item (Join-Path $out "contentFiles\any\any\*.onnx") $models -Force
Copy-Item (Join-Path $out "LICENSE.txt") (Join-Path $models "LibreFace-LICENSE.txt") -Force
Remove-Item -Recurse -Force $out, $tmp
Write-Host "Done. Models in $models:"
Get-ChildItem $models -Filter *.onnx | ForEach-Object { "{0,-34} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB) }
