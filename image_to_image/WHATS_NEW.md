# 🎉 What's New: Inpainting & High-Resolution Features

## 🆕 New Features Added (October 2025)

### 1️⃣ **Inpainting: Selective Image Editing with Masks**

Transform specific parts of your images while keeping others unchanged!

#### 🎭 Two Modes Available

**Inpaint+ Mode** (Standard)
- White in mask = **Areas to MODIFY**
- Black in mask = **Areas to KEEP**
- Use for: Object removal, adding elements, selective style transfer

**Inpaint- Mode** (Inverted)
- White in mask = **Areas to KEEP**
- Black in mask = **Areas to MODIFY**
- Use for: Background changes, keeping subjects intact

#### 📦 New Models

- `sd-inpaint` - Stable Diffusion 1.5 Inpainting
- `sd-2-inpaint` - Stable Diffusion 2.1 Inpainting (better quality)

#### 💻 Quick Example

```python
from simple_image_to_image import ImageToImagePipeline

# Remove object (inpaint+ mode)
pipeline = ImageToImagePipeline(model_name='sd-inpaint')

result = pipeline.transform(
    image="photo.jpg",
    mask_image="object_mask.png",  # White on object to remove
    prompt="empty space, natural background",
    invert_mask=False,  # Inpaint+ mode
    strength=0.99,
)

# Change background (inpaint- mode)
result = pipeline.transform(
    image="portrait.jpg",
    mask_image="subject_mask.png",  # White on subject to keep
    prompt="sunset beach, golden hour, bokeh",
    invert_mask=True,  # Inpaint- mode (INVERTED!)
    strength=0.99,
)
```

#### 📚 Resources

- **[INPAINTING_GUIDE.md](INPAINTING_GUIDE.md)** - Complete guide with mask creation, use cases, tips
- **[inpaint_hires_examples.py](inpaint_hires_examples.py)** - 5 detailed inpainting examples

---

### 2️⃣ **High-Resolution Generation with SDXL**

Generate stunning 1024×1024 images with superior detail!

#### 🎨 SDXL Models

**SDXL Base** (`sdxl-base`)
- Primary high-resolution model
- Native 1024×1024 generation
- Better photorealism than SD 1.5/2.1
- Use alone for fast high-quality results

**SDXL Refiner** (`sdxl-refiner`)
- Detail enhancement model
- Polish final images with fine details
- Use after base for maximum quality
- Works best with `strength=0.2-0.3`

#### 💻 Quick Examples

```python
from simple_image_to_image import ImageToImagePipeline

# Method 1: Fast (base only)
pipeline = ImageToImagePipeline(model_name='sdxl-base')

result = pipeline.transform(
    image="input.jpg",
    prompt="masterpiece, ultra detailed, 8k uhd, professional photography",
    strength=0.65,
    num_inference_steps=50,
)

result[0].save("high_res_1024.png")

# Method 2: Maximum Quality (base + refiner)
base = ImageToImagePipeline(model_name='sdxl-base')
refiner = ImageToImagePipeline(model_name='sdxl-refiner')

# Phase 1: Base (80% of work)
base_result = base.transform(
    image="input.jpg",
    prompt="breathtaking landscape, masterpiece, 8k",
    strength=0.75,
    num_inference_steps=40,
    denoising_end=0.8,  # Stop at 80%
)

# Phase 2: Refiner (final 20% polish)
final = refiner.transform(
    image=base_result[0],
    prompt="breathtaking landscape, masterpiece, 8k",
    strength=0.25,
    num_inference_steps=30,
)

final[0].save("ultra_quality.png")
```

#### 📚 Resources

- **[HIGH_RES_GUIDE.md](HIGH_RES_GUIDE.md)** - Complete SDXL guide with workflows and optimization
- **[inpaint_hires_examples.py](inpaint_hires_examples.py)** - 5 detailed SDXL examples

---

## 🔥 Combined Power: Inpainting + High-Resolution

You can combine both features for ultimate control:

```python
from simple_image_to_image import ImageToImagePipeline
from PIL import Image

# Step 1: Inpaint at standard resolution
inpaint_pipeline = ImageToImagePipeline(model_name='sd-inpaint')

inpainted = inpaint_pipeline.transform(
    image="photo.jpg",
    mask_image="mask.png",
    prompt="beautiful flowers",
    invert_mask=False,
    strength=0.99,
)

# Step 2: Upscale to high-resolution with SDXL
sdxl_pipeline = ImageToImagePipeline(model_name='sdxl-base')

# Resize to 1024×1024 first
img = inpainted[0].resize((1024, 1024), Image.Resampling.LANCZOS)

high_res_result = sdxl_pipeline.transform(
    image=img,
    prompt="beautiful flowers, highly detailed, professional photography, 8k uhd",
    strength=0.45,
    num_inference_steps=50,
)

high_res_result[0].save("inpainted_hires.png")
```

**Example 10 in inpaint_hires_examples.py shows this workflow!**

---

## 📊 Comparison Table

| Feature | Before | After (New) |
|---------|--------|-------------|
| **Models** | 8 models | **15+ models** |
| **Max Resolution** | 512×512 (SD 1.5) | **1024×1024 (SDXL)** |
| **Selective Editing** | ❌ Not available | **✅ Inpainting (inpaint+/inpaint-)** |
| **Mask Support** | ❌ No | **✅ Full mask support** |
| **Detail Quality** | Good | **Excellent (SDXL Refiner)** |
| **Photorealism** | Good | **Superior (SDXL)** |
| **Use Cases** | 5 main types | **9 main types** |

---

## 🎯 New Use Cases Enabled

### 1. Professional Photo Retouching
- Remove unwanted objects seamlessly
- Change backgrounds while keeping subjects
- Upscale to portfolio-ready 1024×1024

### 2. Product Photography
- Remove backgrounds (inpaint+)
- Add professional studio backgrounds (inpaint-)
- Enhance to high-resolution for e-commerce

### 3. Portrait Enhancement
- Keep face, transform background (inpaint-)
- Upscale to high-resolution with SDXL
- Professional studio quality

### 4. Concept Art & Design
- Selective area editing with masks
- Generate at 1024×1024 for print
- Refine details with SDXL refiner

### 5. Real Estate & Architecture
- Remove unwanted elements from property photos
- Change lighting/ambiance with inpainting
- Deliver high-resolution final images

---

## 📖 Complete Documentation

### Quick References
- **[README.md](README.md)** - Updated with new features
- **[INPAINTING_GUIDE.md](INPAINTING_GUIDE.md)** - Complete inpainting tutorial
- **[HIGH_RES_GUIDE.md](HIGH_RES_GUIDE.md)** - Complete SDXL tutorial

### Code Examples
- **[examples.py](examples.py)** - 15 basic examples
- **[inpaint_hires_examples.py](inpaint_hires_examples.py)** - 10 advanced examples

### Troubleshooting
- **[TROUBLESHOOTING.md](TROUBLESHOOTING.md)** - Fix download errors
- **[KAGGLE_SETUP.md](KAGGLE_SETUP.md)** - Setup for Kaggle notebooks

---

## 🚀 Getting Started

### 1. Update Your Code
```python
# Old way (still works)
from simple_image_to_image import transform_image
transform_image(image, prompt)

# New way (more control)
from simple_image_to_image import ImageToImagePipeline

# For inpainting
pipeline = ImageToImagePipeline(model_name='sd-inpaint')
result = pipeline.transform(image, mask_image=mask, prompt=prompt, invert_mask=False)

# For high-resolution
pipeline = ImageToImagePipeline(model_name='sdxl-base')
result = pipeline.transform(image, prompt, strength=0.65)
```

### 2. Try the Examples
```bash
# Run the new examples
python inpaint_hires_examples.py
```

### 3. Read the Guides
- Start with **[INPAINTING_GUIDE.md](INPAINTING_GUIDE.md)** for mask-based editing
- Read **[HIGH_RES_GUIDE.md](HIGH_RES_GUIDE.md)** for high-resolution workflows

---

## ⚡ Performance Notes

### Inpainting
- **Speed**: Similar to standard SD 1.5/2.1
- **VRAM**: ~4-6GB for 512×512
- **Best Results**: Use `strength=0.99` for inpainting

### SDXL
- **Speed**: ~2x slower than SD 1.5 (higher quality)
- **VRAM**: ~8GB for base, ~16GB for base+refiner (sequential)
- **Best Results**: 1024×1024 resolution, 50+ steps

### Tips
- Use **base only** for fast iterations
- Use **base + refiner** for final deliverables
- Use **inpainting** for selective edits before upscaling

---

## 🤔 FAQ

**Q: Can I use inpainting with SDXL?**
A: Not directly yet, but you can inpaint with SD 1.5/2.1, then upscale with SDXL (see Example 10).

**Q: Do I need new dependencies?**
A: No! All models work with the existing `requirements.txt`.

**Q: How do I create masks?**
A: See the mask creation section in [INPAINTING_GUIDE.md](INPAINTING_GUIDE.md) - supports Paint, GIMP, Python, and auto-segmentation.

**Q: Is SDXL slower than SD 1.5?**
A: Yes, about 2x slower, but the quality improvement is significant. Use fewer steps (25-30) for faster results.

**Q: What's the difference between inpaint+ and inpaint-?**
A: 
- **Inpaint+**: White in mask = modify (remove objects, add elements)
- **Inpaint-**: White in mask = keep (preserve subject, change background)

---

## 🎉 Summary

You now have access to:
- ✅ **15+ models** (up from 8)
- ✅ **Inpainting** with mask support (inpaint+ and inpaint-)
- ✅ **High-resolution** SDXL generation (1024×1024)
- ✅ **Base + Refiner** workflow for maximum quality
- ✅ **2 comprehensive guides** (inpainting, SDXL)
- ✅ **10 new examples** showing all new features

**Start exploring the new capabilities today! 🚀🎨✨**

---

**Happy Creating!**
