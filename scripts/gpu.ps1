# Run gentleman with CUDA 12.9 on PATH (fixes stale Cursor/PowerShell sessions).
# Usage:
#   .\scripts\gpu.ps1 bert --device gpu
#   .\scripts\gpu.ps1 bench --device gpu
#   .\scripts\gpu.ps1 rag --device gpu --prompt "Hello" --top-k 3

$ErrorActionPreference = "Stop"

$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if (-not (Test-Path "$cuda\bin\nvcc.exe")) {
    Write-Error "CUDA 12.9 not found at $cuda. Install it or edit this script."
}

$env:CUDA_PATH = $cuda
$env:CUDA_ROOT = $cuda
$env:CUDARC_CUDA_VERSION = "12090"
$env:PATH = "$cuda\bin;$cuda\bin\x64;$env:PATH"

Write-Host "Using CUDA: $cuda"
& nvcc --version | Select-Object -First 4

Set-Location (Split-Path $PSScriptRoot -Parent)
cargo run --release --features cuda -- @args
