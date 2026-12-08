@echo off
echo ==========================================
echo        Windows CUDA Verification
echo ==========================================
echo.

echo [1/3] Checking NVIDIA Driver and Max CUDA Version...
nvidia-smi
if %errorlevel% neq 0 (
    echo [!] nvidia-smi failed or NVIDIA driver not found.
)
echo.

echo [2/3] Checking Installed CUDA Toolkit Compiler...
nvcc --version
if %errorlevel% neq 0 (
    echo [!] nvcc not found in PATH or CUDA Toolkit not installed.
)
echo.

echo [3/3] Checking Python / PyTorch CUDA Runtime Access...
py -c "import torch; print('PyTorch CUDA Available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')" 2>nul
if %errorlevel% neq 0 (
    echo [!] Python or PyTorch is not installed in the default environment.
)
echo.
pause
