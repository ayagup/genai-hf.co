# Troubleshooting Guide

## NumPy Version Compatibility Error

### Error Message
```
AttributeError: _ARRAY_API not found
ValueError: numpy.dtype size changed, may indicate binary incompatibility
```

### Solution

This error occurs when packages compiled against NumPy 1.x are used with NumPy 2.x. Follow these steps:

#### Option 1: Downgrade NumPy (Recommended)

```powershell
# Uninstall current numpy
pip uninstall numpy -y

# Install numpy 1.x
pip install "numpy<2.0.0"

# Reinstall other packages to ensure compatibility
pip install --force-reinstall --no-cache-dir scikit-learn matplotlib
```

#### Option 2: Fresh Environment Setup

1. **Create a new virtual environment:**
```powershell
python -m venv venv_opensora
.\venv_opensora\Scripts\activate
```

2. **Install packages with numpy 1.x first:**
```powershell
pip install "numpy<2.0.0"
pip install -r requirements.txt
```

#### Option 3: Use Conda (Alternative)

```powershell
conda create -n opensora python=3.10
conda activate opensora
conda install numpy=1.24
pip install -r requirements.txt
```

## CUDA Warnings

### Warning Message
```
Unable to register cuFFT factory
Unable to register cuDNN factory
Unable to register cuBLAS factory
```

### Solution
These warnings are generally **harmless** and can be ignored. They occur when TensorFlow and PyTorch both try to register CUDA factories. The code will still run correctly.

To suppress these warnings, add this to the top of your script:
```python
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings
```

## Model Not Found Errors

### Error Message
```
OSError: hpcai-tech/OpenSora is not a valid model identifier
```

### Solution

The OpenSora model might not be publicly available or requires authentication. Try these alternatives:

#### Option 1: Use Alternative Models

Update your model_id to use publicly available text-to-video models:

```python
# Try these models instead:
model_id = "damo-vilab/text-to-video-ms-1.7b"
# or
model_id = "cerspense/zeroscope_v2_576w"
```

#### Option 2: Authenticate with Hugging Face

```powershell
# Install huggingface CLI
pip install huggingface-hub

# Login to Hugging Face
huggingface-cli login
```

Then enter your Hugging Face token when prompted.

## GPU Memory Issues

### Error Message
```
CUDA out of memory
```

### Solutions

1. **Reduce video parameters:**
```python
generate_video(
    prompt="Your prompt",
    num_frames=8,      # Reduced from 16
    height=128,        # Reduced from 256
    width=128,         # Reduced from 256
)
```

2. **Enable more aggressive memory optimizations:**
```python
pipe.enable_attention_slicing()
pipe.enable_vae_tiling()
pipe.enable_sequential_cpu_offload()
```

3. **Use CPU inference:**
```bash
python opensora_inference.py --prompt "Your prompt" --device cpu
```

## Installation Issues

### Package Conflict Errors

If you get dependency conflicts:

```powershell
# Create a fresh environment
python -m venv venv_clean
.\venv_clean\Scripts\activate

# Install in this specific order:
pip install "numpy<2.0.0"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate
pip install -r requirements.txt
```

## Verification Steps

After fixing issues, verify your installation:

```python
# test_installation.py
import torch
import numpy as np

print(f"PyTorch version: {torch.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

try:
    from diffusers import DiffusionPipeline
    print("✓ Diffusers imported successfully")
except Exception as e:
    print(f"✗ Diffusers import failed: {e}")
```

Run this test:
```powershell
python test_installation.py
```

## Still Having Issues?

1. Check Python version: `python --version` (Should be 3.8-3.11)
2. Check pip version: `pip --version`
3. Update pip: `python -m pip install --upgrade pip`
4. Clear pip cache: `pip cache purge`
5. Try installing in a completely fresh virtual environment

## Platform-Specific Notes

### Windows
- Make sure you're using PowerShell or Command Prompt, not Git Bash
- Long path support might be needed: Enable in Windows Settings

### Google Colab
- NumPy 2.x is often pre-installed. Run this first:
```python
!pip uninstall numpy -y
!pip install "numpy<2.0.0"
!pip install -r requirements.txt
```

### Linux/WSL
- Ensure you have build tools installed:
```bash
sudo apt-get update
sudo apt-get install python3-dev build-essential
```
