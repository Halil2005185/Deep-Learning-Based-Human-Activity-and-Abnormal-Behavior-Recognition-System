# Runs the whole pipeline:
#   1. 5-fold CV: Random Forest (raw readings and features) -> results/rf/,
#      Linear SVM (features) -> results/svm/, tasks A and B
#   2. timing runs: fold 25-30, fit + predict 5 times, pinned to the performance cores
#   3. comparison (results/comparison.md), the demo models (models/) and the web interface data
# Takes about 20-30 minutes. For clean timings, close other programs before step 2.
$root = Split-Path $PSScriptRoot -Parent
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
Set-Location $root
$PCORES = 0xFFF   # logical processors 0-11 = the 6 performance cores of the i5-14500HX (2 threads each)

foreach ($m in "rf", "svm") {
    Write-Host "accuracy run (5-fold CV): $m ..."
    New-Item -ItemType Directory -Force "results\$m" | Out-Null
    & ".\bin\$m.exe" | Out-File -Encoding utf8 "results\$m\console.txt"
}

foreach ($m in "rf", "svm") {
    Write-Host "timing run (pinned to P-cores): $m ..."
    $p = Start-Process -FilePath ".\bin\$m.exe" -ArgumentList "timing" -NoNewWindow -PassThru `
         -RedirectStandardOutput "results\$m\timing_console.txt"
    $p.ProcessorAffinity = [IntPtr]$PCORES
    $p.WaitForExit()
}

.\bin\compare.exe
.\bin\demo.exe train
.\bin\demo.exe export   # data for the web interface (frontend/public/data.json)
