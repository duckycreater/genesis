param([string]$Folder='results/smoke',[string[]]$Tasks=@('lm','state'))
New-Item -ItemType Directory -Path $Folder -ErrorAction Stop | Out-Null
$power = Start-Process -FilePath nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw,utilization.gpu,temperature.gpu,clocks.sm,memory.used --format=csv,nounits -lms 250' -RedirectStandardOutput "$Folder/power.csv" -WindowStyle Hidden -PassThru
try {
    python -u train.py $Folder @Tasks 2>&1 | Tee-Object "$Folder/console.txt"
    $status=$LASTEXITCODE
} finally {
    if (!$power.HasExited) {Stop-Process -InputObject $power}
}
exit $status
