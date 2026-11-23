# Start, resume or pause NyayaLM pretraining (PLAN.md 7.5).
#   powershell -File src/pretrain.ps1 start      # fresh run into runs/pretrain (refuses if checkpoints exist)
#   powershell -File src/pretrain.ps1 resume     # continue from the last checkpoint
#   powershell -File src/pretrain.ps1 pause      # finish the current step, checkpoint, exit (~10 s on the full model)
#   powershell -File src/pretrain.ps1 status     # last log lines and whether it is running
# Output goes to runs/pretrain/stdout_<timestamp>.txt (one file per start/resume). TensorBoard: tensorboard --logdir runs
param([Parameter(Mandatory)][ValidateSet("start", "resume", "pause", "status")][string]$Action,
      [string]$Run = "runs/pretrain", [string]$Config = "config/pretrain.yaml")
Set-Location (Split-Path $PSScriptRoot -Parent)

function Get-Trainer {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*train.py*--run*$Run*" }
}

switch ($Action) {
    "pause" {
        if (-not (Get-Trainer)) { "not running"; exit 0 }
        New-Item -ItemType File -Force (Join-Path $Run "STOP") | Out-Null
        "STOP requested: it will checkpoint and exit after the current step."
    }
    "status" {
        $t = Get-Trainer
        if ($t) { "running (pid $($t.ProcessId -join ', '))" } else { "not running" }
        $log = Get-ChildItem $Run -Filter "stdout_*.txt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
        if ($log) { Get-Content $log.FullName -Tail 5 }
    }
    default {
        if (Get-Trainer) { "already running"; exit 1 }
        $ckpts = Get-ChildItem $Run -Filter "step_*.pt" -ErrorAction SilentlyContinue
        if ($Action -eq "start" -and $ckpts) { "checkpoints exist in $Run; use resume"; exit 1 }
        New-Item -ItemType Directory -Force $Run | Out-Null
        $trainArgs = @("src/train.py", "--run", $Run)
        if ($Action -eq "resume") { $trainArgs += "--resume" } else { $trainArgs += @("--config", $Config) }
        $env:PYTHONUNBUFFERED = "1"
        $env:TF_CPP_MIN_LOG_LEVEL = "2"
        $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
        Start-Process python -ArgumentList $trainArgs -NoNewWindow `
            -RedirectStandardOutput (Join-Path $Run "stdout_$stamp.txt") -RedirectStandardError (Join-Path $Run "stderr_$stamp.txt")
        "started: $Action ($Run). Check with: powershell -File src/pretrain.ps1 status"
    }
}
