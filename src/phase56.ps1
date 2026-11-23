# Phase 4 wrap-up, Phase 5 (context extension) and Phase 6 (fine-tuning), one GPU job after another.
#   powershell -File src/phase56.ps1                 # everything, about 4-5 hours
#   powershell -File src/phase56.ps1 -From ft_rr     # resume from a step
# Log: runs/phase56.log. Stops at the first failing step. Pause the context-extension step with
#   New-Item runs/ctx2048/STOP   (then rerun with -From ctx_resume)
param([string]$From = "")
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUNBUFFERED = "1"; $env:TF_CPP_MIN_LOG_LEVEL = "2"
$log = "runs/phase56.log"
$base = "runs/export/nyayalm-110m.pt"; $ext = "runs/export/nyayalm-110m-2k.pt"
# Tee-Object in Windows PowerShell 5.1 writes UTF-16; write the log as UTF-8 so it can be tailed and grepped.
function Write-Log { process { "$_"; Add-Content -Path $log -Value "$_" -Encoding UTF8 } }

$steps = [ordered]@{
    "export_base" = "python src/export_model.py runs/pretrain/step_004578.pt $base"
    "gate4"       = "python src/analyse_run.py runs/pretrain; python src/bits_per_byte.py runs/pretrain/eval.csv; python src/probe_knowledge.py runs/pretrain/step_004578.pt runs/dryrun/step_000572.pt --out results/knowledge_probe.json"
    "mem_2k"      = "python tests/mem_probe.py config/ctx2048.yaml 16"
    "ctx"         = "python src/train.py --config config/ctx2048.yaml --run runs/ctx2048"
    "ctx_resume"  = "python src/train.py --run runs/ctx2048 --resume"
    "export_2k"   = "python src/export_model.py runs/ctx2048/step_000381.pt $ext"
    "gate5"       = "python src/eval_context.py $base $ext --windows 300"
    "ft_rr"       = "python src/tasks/finetune.py rr --ckpt $ext --epochs 5"
    "ft_lner"     = "python src/tasks/finetune.py lner --ckpt $ext --epochs 8 --patience 3"
    "ft_lsi"      = "python src/tasks/finetune.py lsi --ckpt $ext --epochs 3"
    "ft_summ"     = "python src/tasks/finetune.py summ --ckpt $ext --epochs 3"
}
$started = ($From -eq "")
foreach ($name in $steps.Keys) {
    if (-not $started) { if ($name -eq $From) { $started = $true } else { continue } }
    if ($name -eq "ctx_resume" -and $From -ne "ctx_resume") { continue }   # only used when resuming a paused run
    if ($name -eq "ctx" -and (Test-Path "runs/ctx2048/step_000381.pt")) { continue }
    $t0 = Get-Date
    "[$($t0.ToString('HH:mm'))] START $name" | Write-Log
    foreach ($cmd in $steps[$name].Split(";")) {
        $parts = $cmd.Trim().Split(" ")
        & $parts[0] $parts[1..($parts.Length - 1)] 2>&1 | Where-Object { "$_" -notmatch "oneDNN|Warning:" } | Write-Log
        if ($LASTEXITCODE -ne 0) { "[$((Get-Date).ToString('HH:mm'))] FAILED $name (exit $LASTEXITCODE)" | Write-Log; exit 1 }
    }
    "[$((Get-Date).ToString('HH:mm'))] DONE $name ($([int]((Get-Date) - $t0).TotalMinutes) min)" | Write-Log
}
"ALL DONE" | Write-Log
