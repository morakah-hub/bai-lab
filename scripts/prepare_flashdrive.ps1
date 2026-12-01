# Run this on the LAPTOP (it has internet). It downloads everything the PC needs into .\wheels
# so the PC can install with no internet. Then copy the whole bai-lab folder to the flash drive.
#   powershell -ExecutionPolicy Bypass -File scripts\prepare_flashdrive.ps1
# Default is the CUDA 12.6 build of PyTorch. If pytorch.org/get-started recommends another
# (cu128, cu130 ...), pass it:  -Cuda cu128
param([string]$Cuda = "cu126", [string]$Py = "3.13")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force wheels | Out-Null
Write-Host "Downloading PyTorch ($Cuda) for Python $Py on Windows... about 2.5-3 GB"
py -$Py -m pip download torch --index-url "https://download.pytorch.org/whl/$Cuda" -d wheels
Write-Host "Downloading numpy and matplotlib..."
py -$Py -m pip download numpy matplotlib -d wheels
Write-Host ""
Write-Host "Done. Also put the Python $Py Windows installer (python.org, 64-bit) in this folder."
Write-Host "Then copy the whole bai-lab folder to the flash drive."
