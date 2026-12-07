Write-Host "Starting OpenQuant Terminal (FastAPI :8000 + Next.js :3000)..." -ForegroundColor Amber

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Join-Path $root "backend"
$frontendDir = Join-Path $root "frontend"
$pythonExe = Join-Path $backendDir ".venv\Scripts\python.exe"

$backendJob = Start-Process -FilePath $pythonExe -ArgumentList "-m uvicorn app.main:app --host 127.0.0.1 --port 8000" -WorkingDirectory $backendDir -PassThru
$frontendJob = Start-Process -FilePath "npm.cmd" -ArgumentList "run dev" -WorkingDirectory $frontendDir -PassThru

Write-Host "Backend PID: $($backendJob.Id) -> http://127.0.0.1:8000/api/status" -ForegroundColor Green
Write-Host "Frontend PID: $($frontendJob.Id) -> http://localhost:3000" -ForegroundColor Green
Write-Host "Press ENTER to stop both servers..."
[void][System.Console]::ReadLine()

Stop-Process -Id $backendJob.Id -ErrorAction SilentlyContinue
Stop-Process -Id $frontendJob.Id -ErrorAction SilentlyContinue
