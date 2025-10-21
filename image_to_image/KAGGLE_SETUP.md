# 🚀 Kaggle Installation Guide - Image-to-Image Pipeline

## One-Command Installation for Kaggle Notebooks

### Option 1: Install All Dependencies (Recommended)

Copy and paste this into a Kaggle notebook cell:

```python
# Install all required packages
!pip install torch>=2.0.0 torchvision>=0.15.0 diffusers>=0.25.0 transformers>=4.35.0 accelerate>=0.24.0 Pillow>=10.0.0 opencv-python>=4.8.0 'numpy<2.0.0' xformers>=0.0.22 safetensors>=0.4.0 tqdm>=4.66.0 --quiet
```

### Option 2: Minimal Installation (Faster)

If you want just the essentials without xformers:

```python
# Minimal installation (no xformers)
!pip install torch>=2.0.0 torchvision>=0.15.0 diffusers>=0.25.0 transformers>=4.35.0 accelerate>=0.24.0 Pillow>=10.0.0 opencv-python>=4.8.0 'numpy<2.0.0' safetensors>=0.4.0 tqdm>=4.66.0 --quiet
```

### Option 3: With Advanced ControlNet Support

For advanced ControlNet preprocessing capabilities:

```python
# Full installation with ControlNet extras
!pip install torch>=2.0.0 torchvision>=0.15.0 diffusers>=0.25.0 transformers>=4.35.0 accelerate>=0.24.0 Pillow>=10.0.0 opencv-python>=4.8.0 'numpy<2.0.0' xformers>=0.0.22 safetensors>=0.4.0 tqdm>=4.66.0 controlnet-aux>=0.0.6 mediapipe>=0.10.0 timm>=0.9.0 --quiet
```

---

## 📦 Complete Kaggle Setup Script

For a complete setup, use this script in your Kaggle notebook:

```python
# ============================================================================
# KAGGLE SETUP - Image-to-Image Pipeline
# ============================================================================

print("🚀 Installing Image-to-Image Pipeline dependencies...")

# Install all required packages
!pip install torch>=2.0.0 torchvision>=0.15.0 diffusers>=0.25.0 \
    transformers>=4.35.0 accelerate>=0.24.0 Pillow>=10.0.0 \
    opencv-python>=4.8.0 'numpy<2.0.0' xformers>=0.0.22 \
    safetensors>=0.4.0 tqdm>=4.66.0 --quiet --upgrade

print("✅ Installation complete!")

# Verify installation
import torch
import diffusers
import transformers

print(f"\n📊 Installed Versions:")
print(f"  • PyTorch: {torch.__version__}")
print(f"  • Diffusers: {diffusers.__version__}")
print(f"  • Transformers: {transformers.__version__}")
print(f"  • CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"  • GPU: {torch.cuda.get_device_name(0)}")
    print(f"  • VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

print("\n✅ Ready to transform images!")
```

---

## 🎯 Quick Start After Installation

### Basic Example

```python
# After installation, download the pipeline scripts
# (Upload simple_image_to_image.py or copy the code)

from simple_image_to_image import transform_image

# Transform an image
transform_image(
    image_path="/kaggle/input/your-dataset/image.jpg",
    prompt="oil painting by Van Gogh, vibrant colors, starry night style",
    output_dir="/kaggle/working/output/",
    strength=0.75,
    guidance_scale=7.5,
    num_inference_steps=50,
    seed=42,
)
```

### Inline Code (No File Upload Needed)

If you don't want to upload files, here's a standalone version:

```python
# Standalone Image-to-Image for Kaggle
import torch
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline

# Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "runwayml/stable-diffusion-v1-5"

print(f"🚀 Loading model on {device}...")

# Load pipeline
pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    safety_checker=None,
)
pipeline = pipeline.to(device)
pipeline.enable_attention_slicing()

# Load image
image = Image.open("/kaggle/input/your-dataset/image.jpg").convert('RGB')

# Transform
print("🎨 Transforming image...")
result = pipeline(
    prompt="oil painting by Van Gogh, vibrant colors",
    image=image,
    strength=0.75,
    guidance_scale=7.5,
    num_inference_steps=50,
).images[0]

# Save
result.save("/kaggle/working/transformed.png")
print("✅ Done! Check /kaggle/working/transformed.png")
```

---

## 💾 File Management in Kaggle

### Upload Your Scripts

1. Go to **File** → **Upload Files**
2. Upload these files:
   - `simple_image_to_image.py`
   - `multi_gpu_image_to_image.py`
   - `controlnet_image_to_image.py`

### Or Use Kaggle Datasets

1. Create a dataset with all pipeline scripts
2. Add it as input to your notebook
3. Import from the dataset:

```python
import sys
sys.path.append('/kaggle/input/image-to-image-pipeline/')

from simple_image_to_image import transform_image
```

---

## 🔧 Kaggle-Specific Tips

### Memory Management

Kaggle provides 16GB GPU (Tesla P100). If you run out of memory:

```python
pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,  # Use half precision
)
pipeline.enable_attention_slicing()  # Reduce memory
pipeline.enable_model_cpu_offload()  # Offload to CPU
```

### Batch Processing on Kaggle

```python
from pathlib import Path

input_dir = Path("/kaggle/input/your-dataset/")
output_dir = Path("/kaggle/working/output/")
output_dir.mkdir(exist_ok=True)

# Process all images
for img_path in input_dir.glob("*.jpg"):
    print(f"Processing {img_path.name}...")
    
    result = pipeline(
        prompt="your prompt here",
        image=Image.open(img_path),
        strength=0.75,
    ).images[0]
    
    result.save(output_dir / f"{img_path.stem}_transformed.png")
```

### Save Models to Avoid Re-downloading

```python
# First time: download and cache
pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    cache_dir="/kaggle/working/models/",  # Save here
    torch_dtype=torch.float16,
)

# Models are now cached for the session
```

---

## 📊 Expected Performance on Kaggle

| Configuration | Time per Image | Quality |
|--------------|----------------|---------|
| 25 steps, 512x512 | ~10s | Preview |
| 50 steps, 512x512 | ~20s | Good ✅ |
| 75 steps, 512x512 | ~30s | High |
| 50 steps, 768x768 | ~40s | Good, larger |

---

## 🆘 Troubleshooting

### Error: "CUDA out of memory"

```python
# Reduce image size
image = image.resize((512, 512))

# Use fewer steps
num_inference_steps=30

# Enable optimizations
pipeline.enable_attention_slicing()
pipeline.enable_model_cpu_offload()
```

### Error: "No module named..."

```python
# Re-run installation with --upgrade
!pip install diffusers transformers accelerate --upgrade --quiet
```

### Slow Downloads

```python
# Use HF_HUB offline mode if model is cached
import os
os.environ['HF_HUB_OFFLINE'] = '1'
```

---

## 📚 Complete Kaggle Notebook Template

```python
# ============================================================================
# IMAGE-TO-IMAGE TRANSFORMATION - KAGGLE NOTEBOOK
# ============================================================================

# Step 1: Install dependencies
print("📦 Installing dependencies...")
!pip install torch>=2.0.0 diffusers>=0.25.0 transformers>=4.35.0 \
    accelerate>=0.24.0 Pillow>=10.0.0 opencv-python>=4.8.0 \
    'numpy<2.0.0' xformers safetensors tqdm --quiet --upgrade

# Step 2: Import libraries
import torch
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline
from pathlib import Path

# Step 3: Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")
print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")

# Step 4: Load model
print("📦 Loading model...")
pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,
)
pipeline = pipeline.to(device)
pipeline.enable_attention_slicing()

try:
    pipeline.enable_xformers_memory_efficient_attention()
    print("✅ xformers enabled")
except:
    print("⚠️  xformers not available")

# Step 5: Load your image
image_path = "/kaggle/input/your-dataset/image.jpg"
image = Image.open(image_path).convert('RGB')

print(f"📸 Image size: {image.size}")

# Step 6: Transform!
prompt = "oil painting by Van Gogh, starry night style, vibrant colors"
negative_prompt = "blurry, low quality, distorted"

print(f"🎨 Transforming with prompt: {prompt}")

result = pipeline(
    prompt=prompt,
    negative_prompt=negative_prompt,
    image=image,
    strength=0.75,
    guidance_scale=7.5,
    num_inference_steps=50,
    generator=torch.Generator(device=device).manual_seed(42),
).images[0]

# Step 7: Save result
output_path = "/kaggle/working/transformed.png"
result.save(output_path)

print(f"✅ Done! Saved to {output_path}")

# Display result
from IPython.display import display
display(Image.open(output_path))
```

---

## 🎉 You're Ready!

Copy the installation command above and start transforming images on Kaggle!

**Need help?** Check the main README.md for full documentation.
