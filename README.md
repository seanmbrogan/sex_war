# Installation

Install the dependencies and CUDA-enabled PyTorch builds from `requirements.txt`:

```cmd
pip install -r requirements.txt
```

## Verify GPU Support

Run the test script to check your setup:

```cmd
.\CUDA-test.bat
```

On **step 3/3**, confirm you see:

```text
PyTorch CUDA Available: True
```

If step 3/3 shows `False` or the script fails, check that your NVIDIA GPU driver is installed and supports CUDA 12.8.