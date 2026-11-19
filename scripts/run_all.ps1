# Runs the whole pipeline:
#   1. Random Forest 5-fold CV (raw readings and features, tasks A and B) -> results/rf/
#   2. timing run: fold 25-30, fit + predict 5 times, pinned to the performance cores
#   3. comparison (results/comparison.md), the demo models (models/) and the web interface data
# Takes about 20-30 minutes. For clean timings, close other programs before step 2.
$root = Split-Path $PSScriptRoot -Parent
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
Set-Location $root
$PCORES = 0xFFF   # logical processors 0-11 = the 6 performance cores of the i5-14500HX (2 threads each)

Write-Host "accuracy run (5-fold CV) ..."
.\bin\rf.exe | Out-File -Encoding utf8 results\rf\console.txt

Write-Host "timing run (pinned to P-cores) ..."
$p = Start-Process -FilePath ".\bin\rf.exe" -ArgumentList "timing" -NoNewWindow -PassThru `
     -RedirectStandardOutput "results\rf\timing_console.txt"
$p.ProcessorAffinity = [IntPtr]$PCORES
$p.WaitForExit()

.\bin\compare.exe
.\bin\demo.exe train
.\bin\demo.exe export   # data for the web interface (frontend/public/data.json)
