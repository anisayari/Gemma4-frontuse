$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $root
try {
    $connections = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
    if ($connections) {
        throw "Port 8000 is in use. Close the other server before launching Gemma 4 Lab."
    }

    Push-Location (Join-Path $root "web")
    try {
        & npm run build
        if ($LASTEXITCODE -ne 0) {
            throw "Frontend build failed. The backend has not been started."
        }
    }
    finally {
        Pop-Location
    }

    .\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
    if ($LASTEXITCODE -ne 0) {
        throw "Gemma 4 Lab exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
