# Wait until the Supreme Court, FineWeb and IL-TUR downloads have exited, then resume the High Court job.
Set-Location (Split-Path $PSScriptRoot -Parent)
while ($true) {
    $busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'download_(sc|web|iltur)' }
    if (-not $busy) { break }
    Start-Sleep -Seconds 60
}
"other downloads finished at $(Get-Date); starting High Court" | Out-File data\hc_log.txt -Append
python -u src\download_hc.py --words 130000000 --workers 14 *>> data\hc_log.txt
