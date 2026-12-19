param([string]$Name,[string]$Module,[string[]]$Options)
$ErrorActionPreference='Stop'
$root="results/s5/$Name"
New-Item -ItemType Directory -Path $root | Out-Null
$clock=[Diagnostics.Stopwatch]::StartNew()
$power=Start-Process -FilePath nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw,utilization.gpu,temperature.gpu,clocks.sm,memory.used --format=csv,nounits -lms 250' -RedirectStandardOutput "$root/power.csv" -WindowStyle Hidden -PassThru
$status=1
try {
    python -u -m "stage5.$Module" $root @Options 2>&1 | Tee-Object "$root/console.txt"
    $status=$LASTEXITCODE
} finally {
    if (!$power.HasExited) {Stop-Process -InputObject $power}
    @{revision=(git rev-parse HEAD);module=$Module;args=$Options;seconds=$clock.Elapsed.TotalSeconds;exit=$status;cloud_usd=0} | ConvertTo-Json | Set-Content "$root/run.json"
}
exit $status

