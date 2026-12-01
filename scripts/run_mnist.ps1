# The MNIST experiments (60,000 images). This is the one that needs the GPU: a few hours on the 3060 Ti.
# Safe to stop and restart: finished runs are skipped. Leave the window open.
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\python.exe -m bailab.grid --dataset mnist
& .\.venv\Scripts\python.exe -m bailab.report
