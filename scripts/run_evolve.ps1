# Experiment B, longer: 2,000 generations, 3 seeds (about 15-30 min on the PC).
Set-Location (Split-Path $PSScriptRoot -Parent)
foreach ($s in 0,1,2) { & .\.venv\Scripts\python.exe -m bailab.evolve_rules --gens 2000 --seed $s }
& .\.venv\Scripts\python.exe -m bailab.report
