# Creates train\.venv with PyTorch for the GPU of this machine, and builds the engine.
#
#   powershell -ExecutionPolicy Bypass -File train\setup.ps1            # AMD Radeon (ROCm), the default
#   powershell -ExecutionPolicy Bypass -File train\setup.ps1 -Backend cuda
#   powershell -ExecutionPolicy Bypass -File train\setup.ps1 -Backend cpu
#
# The ROCm build is AMD's official PyTorch wheel for Windows (gfx1100 is the RX 7900 series).
# For another Radeon generation, change the device tag, for example gfx1201 for the RX 9070.

param(
    [ValidateSet("rocm", "cuda", "cpu")]
    [string]$Backend = "rocm",
    [string]$Python = "python",
    [string]$RocmDevice = "gfx1100",
    # The ROCm build known to train on this kind of machine; "" takes the newest one.
    [string]$RocmTorch = "2.14.0+rocm10.1.0"
)

# Programs such as cargo and pip write progress to standard error. Windows PowerShell turns that
# into error records, which "Stop" would treat as failures, so each step checks its exit code.
$ErrorActionPreference = "Continue"
$train = $PSScriptRoot
$repo = Split-Path $train -Parent
$venv = Join-Path $train ".venv"

function Step($what) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Setup stopped: $what failed (exit code $LASTEXITCODE)." -ForegroundColor Red
        exit 1
    }
}

if (-not (Test-Path $venv)) {
    Write-Host "Creating $venv"
    & $Python -m venv $venv
    Step "creating the virtual environment with $Python"
}
$py = Join-Path $venv "Scripts\python.exe"
& $py -m pip install --upgrade pip
Step "updating pip"

switch ($Backend) {
    "rocm" {
        $spec = if ($RocmTorch) { "torch[device-$RocmDevice]==$RocmTorch" } else { "torch[device-$RocmDevice]" }
        & $py -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ `
            --extra-index-url https://pypi.org/simple $spec
    }
    "cuda" { & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128 }
    "cpu" { & $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu }
}
Step "installing PyTorch"
& $py -m pip install -r (Join-Path $train "requirements.txt")
Step "installing NumPy"

Write-Host "Building Taida and its training library"
Push-Location $repo
# With these, train.cmd builds Taida with a profile of its own search, which makes it faster.
cmd /c "rustup component add llvm-tools 2>&1"
cmd /c "cargo build --release -p taida -p taida-loader 2>&1"
$built = $LASTEXITCODE
Pop-Location
$LASTEXITCODE = $built
Step "building with cargo (is Rust installed?)"

& $py -c "import torch; n = torch.cuda.device_count(); print('torch', torch.__version__); [print(f'  cuda:{i}', torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30), 'GiB') for i in range(n)]; print('  no GPU: training runs on the CPU') if n == 0 else None"
Step "loading PyTorch"
Write-Host "Ready. Train with  .\train.cmd 3  (hours; run it again to continue)"
