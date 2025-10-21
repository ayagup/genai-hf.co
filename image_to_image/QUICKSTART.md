# 🚀 Quick Start Guide - Image-to-Image

Get started with image-to-image transformations in 5 minutes!

## 1️⃣ Installation (2 minutes)

```bash
# Navigate to the directory
cd image_to_image

# Install dependencies
pip install -r requirements.txt

# Optional: Install xformers for faster inference (highly recommended)
pip install xformers
```

## 2️⃣ Basic Usage (1 minute)

Create a file `test.py`:

```python
from simple_image_to_image import transform_image

# Transform your image
transform_image(
    image_path="your_image.jpg",  # Your input image
    prompt="oil painting by Van Gogh, vibrant colors",  # What you want
    output_dir="./output/",  # Where to save
    strength=0.75,  # How much to change (0.0-1.0)
    seed=42,  # For reproducibility
)
```

Run it:
```bash
python test.py
```

**That's it!** Check `./output/` for your transformed image.

## 3️⃣ Common Use Cases

### 🎨 Style Transfer
```python
transform_image(
    image_path="photo.jpg",
    prompt="watercolor painting, soft colors, artistic",
    strength=0.75,
)
```

### ✨ Photo Enhancement
```python
transform_image(
    image_path="photo.jpg",
    prompt="professional photography, perfect lighting, 8k",
    strength=0.3,  # Low strength for subtle changes
)
```

### 🌈 Scene Transformation
```python
transform_image(
    image_path="landscape.jpg",
    prompt="make it winter with snow",
    model_name='instruct-pix2pix',  # Natural language model
)
```

### 🎯 Precise Control (ControlNet)
```python
from controlnet_image_to_image import controlnet_transform

controlnet_transform(
    image_path="building.jpg",
    prompt="futuristic sci-fi architecture",
    controlnet_type='canny',  # Preserves edges
)
```

### 🎭 Inpainting: Selective Editing 🆕
```python
from simple_image_to_image import ImageToImagePipeline

# Remove object (inpaint+ mode)
pipeline = ImageToImagePipeline(model_name='sd-inpaint')

result = pipeline.transform(
    image="photo.jpg",
    mask_image="mask.png",  # White on object to remove
    prompt="empty space, natural background",
    invert_mask=False,  # Inpaint+ mode
    strength=0.99,
)

# Or change background (inpaint- mode)
result = pipeline.transform(
    image="portrait.jpg",
    mask_image="subject_mask.png",  # White on subject
    prompt="sunset beach, golden hour",
    invert_mask=True,  # Keep subject, change background
    strength=0.99,
)
```

📖 **[See Complete Inpainting Guide](INPAINTING_GUIDE.md)**

### 🎨 High-Resolution with SDXL 🆕
```python
from simple_image_to_image import ImageToImagePipeline

# Upscale to 1024×1024
pipeline = ImageToImagePipeline(model_name='sdxl-base')

result = pipeline.transform(
    image="input.jpg",
    prompt="masterpiece, ultra detailed, 8k uhd, professional",
    strength=0.65,
    num_inference_steps=50,
)

result[0].save("high_res_1024.png")
```

📖 **[See Complete High-Res Guide](HIGH_RES_GUIDE.md)**

## 4️⃣ Batch Processing

Process multiple images at once:

```python
from batch_image_to_image import batch_transform

batch_transform(
    input_dir="./my_photos/",
    output_dir="./transformed/",
    prompt="digital art, highly detailed",
    strength=0.7,
)
```

## 5️⃣ Tips for Best Results

### ✅ Good Prompts
```python
# Specific and descriptive
prompt="oil painting by Van Gogh, starry night style, swirling brushstrokes, vibrant blues and yellows"

# Include quality terms
prompt="professional photography, sharp details, perfect lighting, 8k uhd"

# Reference art styles
prompt="anime style, studio ghibli, detailed, vibrant colors"
```

### ❌ Avoid
```python
# Too vague
prompt="make it pretty"

# Contradictory
prompt="realistic anime"
```

### 🎚️ Parameter Guide

**Strength** (how much to change):
- `0.2-0.4`: Subtle enhancement
- `0.5-0.7`: Moderate transformation ✅ Recommended
- `0.8-1.0`: Dramatic change

**Guidance Scale** (follow prompt):
- `5.0-7.0`: Creative
- `7.5-9.0`: Balanced ✅ Recommended
- `10.0+`: Very literal

**Steps** (quality):
- `25-30`: Fast preview
- `50`: Balanced ✅ Recommended
- `75-100`: High quality

## 🎓 Learn More

**Run examples:**
```bash
# Basic examples
python examples.py

# 🆕 Advanced examples (inpainting & high-res)
python inpaint_hires_examples.py
```

**See all models:**
```python
from multi_gpu_image_to_image import MultiGPUImageToImagePipeline
MultiGPUImageToImagePipeline.list_models()
```

**Read full documentation:**
- **[README.md](README.md)** - Comprehensive guide
- **[INPAINTING_GUIDE.md](INPAINTING_GUIDE.md)** - Inpainting tutorial 🆕
- **[HIGH_RES_GUIDE.md](HIGH_RES_GUIDE.md)** - SDXL tutorial 🆕
- **[WHATS_NEW.md](WHATS_NEW.md)** - New features overview 🆕
- **[examples.py](examples.py)** - 15 basic examples
- **[inpaint_hires_examples.py](inpaint_hires_examples.py)** - 10 advanced examples 🆕

## 🆘 Troubleshooting

### Out of Memory?
```python
from simple_image_to_image import ImageToImagePipeline

pipeline = ImageToImagePipeline(
    enable_attention_slicing=True,
    enable_cpu_offload=True,
)
```

### Poor Quality?
```python
# Increase steps
transform_image(image, prompt, num_inference_steps=75)

# Adjust strength
transform_image(image, prompt, strength=0.65)

# Better prompt
transform_image(
    image,
    prompt="detailed, high quality, professional",
    negative_prompt="blurry, low quality",
)
```

### Too Different from Original?
```python
# Lower strength
transform_image(image, prompt, strength=0.4)

# Or use ControlNet
controlnet_transform(image, prompt, controlnet_type='canny')
```

---

**Ready to transform your images! 🎨✨**

Need help? Check the full [README.md](README.md) or run `python examples.py`
