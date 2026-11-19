# Creates data/processed/X.csv (453 sensor columns) and meta.csv (class, subject)
# from data/raw/unimib_shar_full.csv. No header, numbers only. The raw file is never modified.
$root = Split-Path $PSScriptRoot -Parent
$raw  = Join-Path $root "data\raw\unimib_shar_full.csv"
$out  = Join-Path $root "data\processed"
New-Item -ItemType Directory -Force $out | Out-Null

$reader = [System.IO.StreamReader]::new($raw)
$xw = [System.IO.StreamWriter]::new((Join-Path $out "X.csv"))
$mw = [System.IO.StreamWriter]::new((Join-Path $out "meta.csv"))
$null = $reader.ReadLine()                      # skip header
$n = 0
while (($line = $reader.ReadLine()) -ne $null) {
    $c = $line.Split(',')                       # row,class,class_name,is_fall,subject,trial,x_0..z_150
    $xw.WriteLine(($c[6..($c.Length - 1)] -join ','))
    $mw.WriteLine("$($c[1]),$($c[4])")
    $n++
}
$reader.Close(); $xw.Close(); $mw.Close()
Write-Host "wrote $n samples to $out"
