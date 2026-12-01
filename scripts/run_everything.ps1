# Digits, then Experiment B, then MNIST, then the report. Start it and leave it overnight.
$here = $PSScriptRoot
& "$here\run_digits.ps1"
& "$here\run_evolve.ps1"
& "$here\run_mnist.ps1"
Write-Host "Finished. Copy the results folder and RESULTS.md back to the laptop."
