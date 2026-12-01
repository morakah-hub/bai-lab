# All digit experiments, 3 seeds each (about 10-20 min on the PC). Safe to stop and restart: finished runs are skipped.
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\python.exe -m bailab.grid --dataset digits
& .\.venv\Scripts\python.exe -m bailab.report
