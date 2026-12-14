# Segmented parallel downloader using curl.exe (works where python-requests stalls on EBI).
# Usage: ./fetch_curl.ps1 -Url <url> -Out <file> [-Conns 6] [-SegMB 200]
param(
  [Parameter(Mandatory=$true)][string]$Url,
  [Parameter(Mandatory=$true)][string]$Out,
  [int]$Conns = 6,
  [int]$SegMB = 200
)
$ErrorActionPreference = 'Stop'
$outDir = Split-Path -Parent $Out
if (-not (Test-Path $outDir)) { New-Item -ItemType Directory -Force -Path $outDir | Out-Null }

$hdr = & curl.exe -sIL --max-time 60 $Url 2>$null
$lenLine = $hdr | Select-String -Pattern '^content-length:\s*(\d+)' | Select-Object -Last 1
if (-not $lenLine) { throw "cannot get content-length for $Url" }
$size = [int64]$lenLine.Matches[0].Groups[1].Value
Write-Output ("remote size: {0:N1} MB" -f ($size/1MB))

$segBytes = [int64]$SegMB * 1MB
$segments = [int][math]::Ceiling([double]$size / [double]$segBytes)
Write-Output "segments: $segments (conns=$Conns, seg=$SegMB MB)"

$prefix = Join-Path $outDir (Split-Path -Leaf $Out)

function Get-SegPlan([int]$i) {
  $start = [int64]$i * $segBytes
  $end = [math]::Min($start + $segBytes - 1, $size - 1)
  return @{ Start = $start; End = $end; Want = ($end - $start + 1); File = "$prefix.seg$i" }
}

$queue = New-Object System.Collections.ArrayList
for ($i = 0; $i -lt $segments; $i++) {
  $p = Get-SegPlan $i
  $have = if (Test-Path $p.File) { (Get-Item $p.File).Length } else { [int64]0 }
  if ($have -lt $p.Want) { [void]$queue.Add($i) }
}

$round = 0
while ($queue.Count -gt 0 -and $round -lt 40) {
  $round++
  $batch = @($queue | Select-Object -First $Conns)
  $procs = @()
  foreach ($i in $batch) {
    $p = Get-SegPlan $i
    $have = if (Test-Path $p.File) { (Get-Item $p.File).Length } else { [int64]0 }
    $s = $p.Start + $have
    $procs += Start-Process -FilePath 'curl.exe' -ArgumentList @('-sL','--max-time','1800','--retry','3','--retry-delay','5','-r',"$s-$($p.End)",'-o',$p.File,$Url) -PassThru -WindowStyle Hidden
  }
  $procs | Wait-Process -Timeout 1900
  $procs | ForEach-Object { if (-not $_.HasExited) { $_.Kill() } }
  foreach ($i in $batch) {
    $p = Get-SegPlan $i
    $have = if (Test-Path $p.File) { (Get-Item $p.File).Length } else { [int64]0 }
    if ($have -ge $p.Want) { [void]$queue.Remove($i) }
  }
  $done = $segments - $queue.Count
  Write-Output ("round {0}: segments complete {1}/{2}" -f $round, $done, $segments)
}

if ($queue.Count -gt 0) { throw ("incomplete segments: " + ($queue -join ',')) }

# assemble
$asm = "$prefix.assembling"
$w = [IO.File]::Open($asm, [IO.FileMode]::Create)
try {
  for ($i = 0; $i -lt $segments; $i++) {
    $p = Get-SegPlan $i
    $r = [IO.File]::OpenRead($p.File)
    try { $r.CopyTo($w) } finally { $r.Dispose() }
  }
} finally { $w.Dispose() }
Move-Item -LiteralPath $asm -Destination $Out -Force
Get-ChildItem -LiteralPath $outDir -Filter ((Split-Path -Leaf $Out) + '.seg*') | Remove-Item -Force

$final = (Get-Item $Out).Length
Write-Output ("DONE size={0:N1} MB expected={1:N1} MB" -f ($final/1MB), ($size/1MB))
Write-Output ("sha256=" + (Get-FileHash -LiteralPath $Out -Algorithm SHA256).Hash.ToLower())
