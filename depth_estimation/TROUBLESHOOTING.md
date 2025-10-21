# 🔧 Troubleshooting Guide

## Common Issues and Solutions

### 1. CUDA Out of Memory

**Error:**
```
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate X.XX GiB
```

**Solutions:**

**Option A: Reduce Image Size**
```python
estimate_depth_multi_gpu(
    image_path="input.jpg",
    max_image_size=512  # Try 512, 256, or smaller
)
```

**Option B: Use Smaller Model**
```python
estimate_depth_multi_gpu(
    image_path="input.jpg",
    model_id="depth-anything-small"  # Smallest, fastest
)
```

**Option C: Clear GPU Memory**
```python
import torch, gc

torch.cuda.empty_cache()
gc.collect()

# Then run your script
```

**Option D: Enable Multi-GPU**
```python
# Distributes load across GPUs
estimate_depth_multi_gpu(
    image_path="input.jpg",
    use_multi_gpu=True
)
```

---

### 2. Model Download Fails

**Error:**
```
OSError: Can't load model from 'model-name'
```

**Solutions:**

**Check Internet Connection:**
```bash
# Test connection to Hugging Face
curl -I https://huggingface.co
```

**Set Cache Directory:**
```python
import os
os.environ['HF_HOME'] = '/path/to/cache'
```

**Manual Download:**
```python
from transformers import AutoModelForDepthEstimation

# This will download and cache the model
model = AutoModelForDepthEstimation.from_pretrained(
    "Intel/dpt-large",
    cache_dir="/your/cache/path"
)
```

---

### 3. Import Errors

**Error:**
```
ModuleNotFoundError: No module named 'transformers'
```

**Solution:**

**Reinstall Dependencies:**
```bash
pip install -r requirements.txt
```

Or individually:
```bash
pip install torch transformers accelerate pillow matplotlib "numpy<2.0.0"
```

**In Jupyter/Colab:**
```python
!pip install -q torch transformers accelerate pillow matplotlib "numpy<2.0.0"
```

---

### 4. NumPy Compatibility Error

**Error:**
```
numpy.core._exceptions._ArrayMemoryError: Unable to allocate...
```

**Solution:**

**Downgrade NumPy:**
```bash
pip install "numpy<2.0.0"
```

Or:
```bash
pip install numpy==1.24.3
```

---

### 5. Slow Performance

**Issue:** Depth estimation takes too long

**Solutions:**

**1. Use Smaller Model:**
```python
# Fastest
model_id="depth-anything-small"

# Fast
model_id="depth-anything-base"

# Slow but best quality
model_id="depth-anything-large"
```

**2. Reduce Image Size:**
```python
max_image_size=512  # vs 1024 or larger
```

**3. Check GPU Usage:**
```bash
# Monitor GPU usage in real-time
nvidia-smi -l 1
```

**4. Verify CUDA:**
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
```

---

### 6. Poor Quality Depth Maps

**Issue:** Depth maps look incorrect or low quality

**Solutions:**

**1. Use Better Model:**
```python
# Best quality
model_id="depth-anything-large"

# Good for indoor scenes
model_id="glpn-nyu"

# Good for outdoor/driving
model_id="glpn-kitti"
```

**2. Adjust Image Size:**
```python
# Don't resize too small
max_image_size=1024  # Better than 512 for quality
```

**3. Try Different Colormap:**
```python
# Better contrast
colormap="plasma"

# More natural
colormap="turbo"
```

---

### 7. Image Loading Errors

**Error:**
```
PIL.UnidentifiedImageError: cannot identify image file
```

**Solutions:**

**Check File Format:**
```python
from PIL import Image

# Convert to RGB
image = Image.open("input.jpg").convert('RGB')
```

**Supported Formats:**
- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- WebP (.webp)

**For URLs:**
```python
# Use URL loading
estimate_depth_multi_gpu(
    image_path="https://example.com/image.jpg"
)
```

---

### 8. Multi-GPU Not Working

**Issue:** Using only one GPU despite having multiple

**Solutions:**

**1. Check GPU Visibility:**
```python
import torch
print(f"Visible GPUs: {torch.cuda.device_count()}")
```

**2. Verify DataParallel:**
```python
# In the script, check this line works:
model = torch.nn.DataParallel(model)
```

**3. Force Multi-GPU:**
```python
estimate_depth_multi_gpu(
    image_path="input.jpg",
    use_multi_gpu=True  # Explicitly enable
)
```

**4. Check CUDA_VISIBLE_DEVICES:**
```bash
# Show all GPUs
echo $CUDA_VISIBLE_DEVICES

# Or in Python
import os
print(os.environ.get('CUDA_VISIBLE_DEVICES', 'all'))
```

---

### 9. Output Quality Issues

**Issue:** Output images are blurry or pixelated

**Solutions:**

**1. Save at Higher Resolution:**
The output is resized to match input. Use larger input:
```python
# Don't limit size too much
max_image_size=2048  # vs 512
```

**2. Save Raw Depth:**
```python
estimate_depth_multi_gpu(
    image_path="input.jpg",
    save_raw=True  # Saves .npy with raw values
)
```

**3. Use High-Quality Colormap:**
```python
# Better for professional use
colormap="viridis"  # Perceptually uniform
```

---

### 10. Permission Errors

**Error:**
```
PermissionError: [Errno 13] Permission denied
```

**Solutions:**

**Check Output Directory:**
```python
import os
os.makedirs("output_dir", exist_ok=True)
```

**Use Absolute Paths:**
```python
output_path="/absolute/path/to/output.png"
```

**Check Write Permissions:**
```bash
ls -la output_directory/
```

---

## Testing Installation

Run the test script to verify everything works:

```bash
python test_installation.py
```

This will:
- ✓ Check all dependencies
- ✓ Test CUDA availability
- ✓ Load a test model
- ✓ Run sample inference

---

## Getting Help

If issues persist:

1. **Check logs** - Look for error messages and stack traces
2. **Test with simple case** - Try the smallest model on a small image
3. **Check GPU memory** - Run `nvidia-smi` to see usage
4. **Update dependencies** - `pip install --upgrade torch transformers`
5. **Check GitHub issues** - Search for similar problems

## System Requirements

### Minimum:
- Python 3.8+
- 4GB RAM
- CPU (slow but works)

### Recommended:
- Python 3.10+
- 16GB RAM
- NVIDIA GPU with 8GB+ VRAM
- CUDA 11.8+

### Optimal:
- Python 3.11
- 32GB RAM
- Multiple NVIDIA GPUs with 12GB+ VRAM each
- CUDA 12.0+

---

## Quick Fixes

```bash
# Fix 1: Complete reinstall
pip uninstall torch transformers -y
pip install torch transformers accelerate

# Fix 2: Clear cache
rm -rf ~/.cache/huggingface/

# Fix 3: Update pip
python -m pip install --upgrade pip

# Fix 4: Force CPU mode (if GPU issues)
export CUDA_VISIBLE_DEVICES=""
```

---

**Still having issues?** Check the examples in `QUICKSTART.md` or run `test_installation.py`.
