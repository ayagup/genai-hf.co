# 🔧 Troubleshooting Guide - Model Download Issues

## Problem: HTTP 500 Errors When Downloading Models

You're seeing errors like:
```
Status Code: 500. Retrying...
Unable to register cuFFT factory
```

This happens when HuggingFace servers are overloaded or having issues.

---

## 🚀 Quick Solutions

### **Solution 1: Use Local Cache (Recommended)**

If you've partially downloaded the model, it's cached. Force use of cache:

```python
import os
os.environ['HF_HUB_OFFLINE'] = '1'  # Use only cached files

from simple_image_to_image import transform_image

transform_image(
    image_path="input.jpg",
    prompt="oil painting",
    model_name='sd-img2img',
)
```

### **Solution 2: Manual Download with Resume**

Download the model separately with better error handling:

```python
from huggingface_hub import snapshot_download
import os

# Set cache directory
cache_dir = "./models_cache"
os.makedirs(cache_dir, exist_ok=True)

print("📥 Downloading model with resume support...")

try:
    model_path = snapshot_download(
        repo_id="runwayml/stable-diffusion-v1-5",
        cache_dir=cache_dir,
        resume_download=True,
        max_workers=4,  # Parallel downloads
    )
    print(f"✅ Model downloaded to: {model_path}")
except Exception as e:
    print(f"❌ Error: {e}")
    print("💡 Try running again - downloads will resume from where they stopped")
```

### **Solution 3: Use Smaller/Alternative Models**

Instead of SD 1.5 (3.4GB), try smaller models:

```python
from simple_image_to_image import ImageToImagePipeline

# Option 1: Use SD 2.1 (sometimes has better availability)
pipeline = ImageToImagePipeline(model_name='sd-2-img2img')

# Option 2: Use InstructPix2Pix (different server)
pipeline = ImageToImagePipeline(model_name='instruct-pix2pix')
```

### **Solution 4: Wait and Retry**

Sometimes HuggingFace servers are temporarily overloaded:

```python
import time

def download_with_retry(model_name, max_retries=5):
    """Download with exponential backoff."""
    from simple_image_to_image import ImageToImagePipeline
    
    for attempt in range(max_retries):
        try:
            print(f"🔄 Attempt {attempt + 1}/{max_retries}")
            pipeline = ImageToImagePipeline(model_name=model_name)
            print("✅ Success!")
            return pipeline
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) * 30  # 30s, 60s, 120s, 240s...
                print(f"❌ Failed: {e}")
                print(f"⏳ Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            else:
                raise

# Use it
pipeline = download_with_retry('sd-img2img')
```

---

## 🛠️ Advanced Solutions

### **Solution 5: Use Mirror/Alternative Source**

Download from HuggingFace mirror:

```python
import os

# Use mirror (China users)
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# Or use specific mirror
# os.environ['HF_ENDPOINT'] = 'https://huggingface.co'

from simple_image_to_image import transform_image

transform_image(
    image_path="input.jpg",
    prompt="oil painting",
)
```

### **Solution 6: Download via CLI First**

Use HuggingFace CLI for more reliable downloads:

```bash
# Install CLI
pip install huggingface_hub[cli]

# Login (optional, for private models)
huggingface-cli login

# Download model
huggingface-cli download runwayml/stable-diffusion-v1-5 --resume-download --local-dir ./models/sd-1-5

# Then use local path
```

```python
from diffusers import StableDiffusionImg2ImgPipeline

pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
    "./models/sd-1-5",
    local_files_only=True,
    torch_dtype=torch.float16,
)
```

### **Solution 7: Increase Timeout**

```python
import os

# Increase timeout to 10 minutes
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '600'

# Enable faster transfer protocol
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'

# Then load normally
from simple_image_to_image import transform_image
transform_image(image_path="input.jpg", prompt="oil painting")
```

### **Solution 8: Use Pre-Downloaded Models**

If you have the model elsewhere:

```python
import shutil
from pathlib import Path

# Copy pre-downloaded model to cache
cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
cache_dir.mkdir(parents=True, exist_ok=True)

# Copy your model directory to cache
# Then load normally
```

---

## 🔍 Debugging Steps

### Check What's Already Downloaded

```python
from pathlib import Path

cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
print("📁 Cached models:")

for model_dir in cache_dir.glob("models--*"):
    model_name = model_dir.name.replace("models--", "").replace("--", "/")
    size_mb = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) / 1024 / 1024
    print(f"  • {model_name}: {size_mb:.1f} MB")
```

### Clear Cache and Start Fresh

```python
import shutil
from pathlib import Path

cache_dir = Path.home() / ".cache" / "huggingface" / "hub"

# Clear specific model
model_cache = cache_dir / "models--runwayml--stable-diffusion-v1-5"
if model_cache.exists():
    shutil.rmtree(model_cache)
    print("✅ Cache cleared")

# Then download again
```

### Test Connection to HuggingFace

```python
import requests

def test_hf_connection():
    """Test connection to HuggingFace."""
    try:
        response = requests.get("https://huggingface.co/api/models/runwayml/stable-diffusion-v1-5", timeout=10)
        if response.status_code == 200:
            print("✅ HuggingFace API is reachable")
            return True
        else:
            print(f"⚠️  HuggingFace returned status: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Cannot reach HuggingFace: {e}")
        return False

test_hf_connection()
```

---

## 🎯 Recommended Workflow

### For First Time Users:

1. **Check connection**:
   ```python
   # Run the connection test above
   ```

2. **Start with smaller model**:
   ```python
   # InstructPix2Pix is smaller and faster
   from simple_image_to_image import transform_image
   transform_image(
       image_path="input.jpg",
       prompt="make it artistic",
       model_name='instruct-pix2pix',  # Smaller, faster
   )
   ```

3. **Once that works, try SD 1.5**:
   ```python
   transform_image(
       image_path="input.jpg",
       prompt="oil painting",
       model_name='sd-img2img',
   )
   ```

### If Downloads Keep Failing:

1. **Use alternative model sources**:
   - Try ModelScope (China): https://www.modelscope.cn/
   - Try Civitai: https://civitai.com/
   - Download manually and load locally

2. **Check your internet**:
   - Large files (3.4GB for SD 1.5)
   - Stable connection needed
   - Consider downloading overnight

3. **Use VPN if in restricted region**:
   - Some regions have limited HuggingFace access
   - VPN can help with connectivity

---

## 🚨 Common Errors

### Error: "Unable to register cuFFT factory"

**This is a WARNING, not an error!** It's from TensorFlow/XLA and can be safely ignored.

```python
import warnings
warnings.filterwarnings('ignore')

# Or suppress specific warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
```

### Error: "Connection timeout"

```python
# Increase timeout
import os
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '600'  # 10 minutes
```

### Error: "Disk space"

```python
# Check free space (models are 3-4GB each)
import shutil
disk = shutil.disk_usage("/")
print(f"Free space: {disk.free / (1024**3):.1f} GB")
```

### Error: "403 Forbidden"

```python
# Need authentication
from huggingface_hub import login
login()  # Enter your HF token
```

---

## 📝 Prevention Tips

1. **Download once, use many times**:
   - Models are cached automatically
   - Subsequent loads are instant

2. **Use stable internet**:
   - Don't download on mobile hotspot
   - Wired connection preferred

3. **Download during off-peak hours**:
   - Late night/early morning (your timezone)
   - HuggingFace servers less loaded

4. **Keep cache directory**:
   - Don't delete `~/.cache/huggingface/`
   - Saves hours of re-downloading

---

## ✅ Success Checklist

Before reporting issues, verify:

- [ ] Internet connection is stable
- [ ] At least 10GB free disk space
- [ ] Can access https://huggingface.co in browser
- [ ] Tried smaller models first
- [ ] Waited and retried (servers may be temporarily down)
- [ ] Checked if model is partially cached

---

## 💡 Quick Fix Script

Run this to diagnose and fix common issues:

```python
import os
import requests
import shutil
from pathlib import Path

print("🔍 Diagnosing image-to-image setup...\n")

# 1. Check disk space
disk = shutil.disk_usage("/")
free_gb = disk.free / (1024**3)
print(f"💾 Free disk space: {free_gb:.1f} GB")
if free_gb < 10:
    print("⚠️  Warning: Less than 10GB free. Need ~5GB per model.")

# 2. Check HuggingFace connection
print("\n🌐 Testing HuggingFace connection...")
try:
    response = requests.get("https://huggingface.co", timeout=10)
    print(f"✅ HuggingFace reachable (status: {response.status_code})")
except Exception as e:
    print(f"❌ Cannot reach HuggingFace: {e}")

# 3. Check cache
cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
if cache_dir.exists():
    cached_models = list(cache_dir.glob("models--*"))
    print(f"\n📦 Found {len(cached_models)} cached models")
    for model in cached_models[:5]:  # Show first 5
        name = model.name.replace("models--", "").replace("--", "/")
        print(f"  • {name}")
else:
    print("\n📦 No cached models yet")

# 4. Set optimal environment
print("\n⚙️  Configuring environment...")
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '600'
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
print("✅ Environment configured")

print("\n🎯 Ready to try downloading!")
print("Run: python simple_image_to_image.py")
```

---

**Need more help?** Check the main README.md or create an issue with:
- Error messages
- Your internet speed
- How much downloaded before failing
