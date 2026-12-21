# run_new_pedestrian.ps1 - insert a pedestrian from the library into a job and export the video.
# Unlike run_final.ps1 this does NOT edit any source file. Run from the project root (next to common, modules, tools):
#
#   1. check the placement first (writes data\jobs\demo\05_pedestrians_preview.jpg, changes no frames):
#        powershell -ExecutionPolicy Bypass -File .\run_new_pedestrian.ps1 -Id saree_woman_001 -PreviewOnly
#   2. then the real run:
#        powershell -ExecutionPolicy Bypass -File .\run_new_pedestrian.ps1 -Id saree_woman_001
#
# -Id is the asset id you gave to tools.add_pedestrian. Use -Sprite instead to point at any ZIP or folder.

param(
    [string]$Id      = "",
    [string]$Sprite  = "",
    [string]$Job     = "demo",
    [double]$X       = 0.57,    # start feet, fraction of width
    [double]$Y       = 0.655,   # start feet, fraction of height
    [double]$H0      = 0.20,    # height at start (fraction of frame height)
    [double]$EndX    = 0.95,
    [double]$EndY    = 0.635,
    [double]$H1      = 0.18,    # height at end (tools: python -m modules.pedestrian_insertion.perspective ...)
    [double]$Start   = 0.0,     # seconds into the clip
    [double]$Dur     = 3.5,
    [double]$HoodY   = 0.94,    # hidden below this row (car bonnet)
    [switch]$Flip,              # mirror him if he faces the wrong way
    [switch]$PreviewOnly
)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
if ($Sprite -eq "" -and $Id -ne "") { $Sprite = "pedestrian_library\sequences\$Id\frames" }
if ($Sprite -eq "") { Write-Host "Give -Id <asset id> or -Sprite <zip or folder>." -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Sprite)) { Write-Host "Not found: $Sprite" -ForegroundColor Red; exit 1 }
$jobDir = "data\jobs\$Job"
if (-not (Test-Path "$jobDir\01_frames\DONE")) {
    Write-Host "No extracted frames for job '$Job'. Run first:" -ForegroundColor Red
    Write-Host "  python -m modules.video_processing.frame_extraction --video data\input\YOUR.mp4 --job $Job --width 1280"
    exit 1
}

$args_ = @("-m", "modules.pedestrian_insertion.pedestrian_insertion", "--job", $Job, "--sprite", $Sprite,
    "--x", $X, "--y", $Y, "--height", $H0, "--end-x", $EndX, "--end-y", $EndY, "--end-height", $H1,
    "--start-time", $Start, "--duration", $Dur, "--track-camera")
if ($Flip) { $args_ += "--flip" }

if ($PreviewOnly) {
    python @args_ "--preview-only"
    Write-Host "`nOpen $jobDir\05_pedestrians_preview.jpg and check feet / size / direction." -ForegroundColor Green
    Write-Host "Happy? Run again without -PreviewOnly. Facing the wrong way? Add -Flip."
    exit 0
}

Write-Host "[1/3] Deleting old results..." -ForegroundColor Cyan
Remove-Item -Recurse -Force "$jobDir\05_pedestrians" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "$jobDir\07_delayed"     -ErrorAction SilentlyContinue
Remove-Item -Force "$jobDir\output\final.mp4"        -ErrorAction SilentlyContinue
if (Test-Path "$jobDir\output\final.mp4") {
    Write-Host "final.mp4 is locked: close any player showing it and run again." -ForegroundColor Red; exit 1
}

Write-Host "[2/3] Inserting the pedestrian..." -ForegroundColor Cyan
python @args_
if (-not (Test-Path "$jobDir\05_pedestrians\DONE")) { Write-Host "The pedestrian stage did not finish (see the error above)." -ForegroundColor Red; exit 1 }

Write-Host "[3/3] Exporting the video..." -ForegroundColor Cyan
python -m modules.video_processing.video_export --job $Job
if (-not (Test-Path "$jobDir\output\final.mp4")) { Write-Host "Export failed (see the error above)." -ForegroundColor Red; exit 1 }
$fresh = "$jobDir\output\final_$(Get-Date -Format HHmmss).mp4"
Copy-Item "$jobDir\output\final.mp4" $fresh
Write-Host "`nDone: $fresh" -ForegroundColor Green
Start-Process $fresh
