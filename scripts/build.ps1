# Builds the programs into bin/. Usage: .\scripts\build.ps1 [name ...]   (default: all)
# Uses the MSYS2 UCRT64 g++ (C++17, mlpack 4.8). No OpenMP -> deterministic results.
$root = Split-Path $PSScriptRoot -Parent
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
Set-Location $root
New-Item -ItemType Directory -Force bin | Out-Null

$programs = [ordered]@{
    rf      = "src/models/rf.cpp"
    svm     = "src/models/svm.cpp"
    compare = "src/tools/compare.cpp"
    demo    = "src/tools/demo.cpp"
    tests   = "tests/tests.cpp"
}
$names = if ($args.Count) { $args } else { $programs.Keys }
foreach ($name in $names) {
    $src = $programs[$name]
    if (-not $src) { Write-Host "unknown program: $name"; exit 1 }
    Write-Host "building bin/$name.exe"
    g++ -std=c++17 -O2 -Iinclude $src -o "bin/$name.exe" -larmadillo
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name"; exit 1 }
}
