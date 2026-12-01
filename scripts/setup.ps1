# Run this on the PC (or any Windows machine), from the bai-lab folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# Uses .\wheels if it exists (offline install from the flash drive), otherwise the internet.
param([string]$Py = "3.13", [string]$Cuda = "cu126")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Test-Path .venv)) { py -$Py -m venv .venv }
if (Test-Path wheels) {
    Write-Host "Installing from the wheels folder (offline)..."
    & .\.venv\Scripts\python.exe -m pip install --no-index --find-links wheels torch numpy matplotlib
} else {
    Write-Host "Installing from the internet..."
    & .\.venv\Scripts\python.exe -m pip install torch --index-url "https://download.pytorch.org/whl/$Cuda"
    & .\.venv\Scripts\python.exe -m pip install numpy matplotlib
}
& .\.venv\Scripts\python.exe scripts\check_gpu.py
& .\.venv\Scripts\python.exe -m tests.test_bailab
