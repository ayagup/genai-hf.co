# 🎨 High-Resolution Image Generation Guide (SDXL)

## What is SDXL?

**Stable Diffusion XL (SDXL)** is the latest generation of Stable Diffusion models designed for **high-resolution** image generation. It excels at creating detailed images at **1024×1024 and higher** resolutions.

---

## 🚀 Why Use SDXL?

| Feature | Standard SD (1.5/2.1) | SDXL |
|---------|----------------------|------|
| **Native Resolution** | 512×512 | 1024×1024 |
| **Detail Quality** | Good | Excellent |
| **Text Rendering** | Poor | Much Better |
| **Photorealism** | Good | Superior |
| **Speed** | Fast | Slower |
| **VRAM Usage** | ~4GB | ~8GB |

---

## 📦 Two Models: Base + Refiner

### **SDXL Base** (`sdxl-base`)
- Primary generation model
- Creates the main structure and composition
- Use alone for faster results
- Output: High-quality 1024×1024 images

### **SDXL Refiner** (`sdxl-refiner`)
- Enhancement/detail model
- Adds fine details and polish
- Use after base for maximum quality
- Works best with `strength=0.2-0.3`

### **Recommended Workflow**
```
Base (denoising_end=0.8) → Refiner (strength=0.25)
```
Base does 80% of the work, Refiner adds final 20% details.

---

## 🚀 Quick Examples

### Example 1: SDXL Base Only (Fast)

```python
from simple_image_to_image import ImageToImagePipeline

# Load SDXL base
pipeline = ImageToImagePipeline(model_name='sdxl-base')

# Transform image to high resolution
result = pipeline.transform(
    image="input_512.jpg",  # Can be any size
    prompt="masterpiece, ultra detailed, 8k uhd, photorealistic portrait, professional lighting",
    negative_prompt="blurry, low quality, distorted, cartoon",
    strength=0.65,
    guidance_scale=7.5,
    num_inference_steps=50,
    seed=42,
)

# Save 1024×1024 result
result[0].save("high_res_base.png")
```

**Result**: High-quality 1024×1024 image with good details.

### Example 2: Base + Refiner (Maximum Quality)

```python
from simple_image_to_image import ImageToImagePipeline

# Step 1: Base generation
base_pipeline = ImageToImagePipeline(model_name='sdxl-base')

base_result = base_pipeline.transform(
    image="input.jpg",
    prompt="breathtaking landscape, majestic mountains, golden hour, professional photography",
    negative_prompt="blurry, low quality, distorted",
    strength=0.75,
    num_inference_steps=40,
    denoising_end=0.8,  # Stop at 80% for refiner
    seed=42,
)

# Save intermediate result
base_result[0].save("base_output.png")

# Step 2: Refiner enhancement
refiner_pipeline = ImageToImagePipeline(model_name='sdxl-refiner')

final_result = refiner_pipeline.transform(
    image=base_result[0],  # Use base output
    prompt="breathtaking landscape, majestic mountains, golden hour, professional photography",
    negative_prompt="blurry, low quality, distorted",
    strength=0.25,  # Light touch for refinement
    num_inference_steps=30,
    seed=42,
)

# Save final result
final_result[0].save("refined_output.png")
```

**Result**: Maximum quality with enhanced fine details.

---

## 🎯 Common Use Cases

### 1. **Upscaling Low-Res Images**
```python
# Take 512×512 and make it 1024×1024
pipeline = ImageToImagePipeline(model_name='sdxl-base')

result = pipeline.transform(
    image="low_res_512.jpg",
    prompt="enhance details, sharp, high quality, photorealistic",
    strength=0.35,  # Low strength to preserve original
    num_inference_steps=50,
)

result[0].save("upscaled_1024.png")
```

### 2. **Professional Photo Enhancement**
```python
# Enhance a portrait
pipeline = ImageToImagePipeline(model_name='sdxl-base')

result = pipeline.transform(
    image="portrait.jpg",
    prompt="professional studio portrait, perfect skin, dramatic lighting, high quality, 8k",
    negative_prompt="blurry, low quality, distorted features, bad anatomy",
    strength=0.45,
    guidance_scale=8.0,
    num_inference_steps=75,
)

result[0].save("enhanced_portrait.png")
```

### 3. **Artistic Style Transfer (High-Res)**
```python
# Convert to oil painting at high resolution
pipeline = ImageToImagePipeline(model_name='sdxl-base')

result = pipeline.transform(
    image="photo.jpg",
    prompt="oil painting by Rembrandt, classical style, rich colors, masterpiece",
    strength=0.85,
    num_inference_steps=50,
)

result[0].save("oil_painting_1024.png")
```

### 4. **Concept Art Creation**
```python
# Transform sketch to detailed concept art
pipeline = ImageToImagePipeline(model_name='sdxl-base')

result = pipeline.transform(
    image="sketch.jpg",
    prompt="detailed concept art, sci-fi city, cyberpunk, neon lights, highly detailed, artstation trending",
    strength=0.90,
    num_inference_steps=60,
)

result[0].save("concept_art.png")
```

### 5. **Product Photography**
```python
# Enhance product photos
pipeline = ImageToImagePipeline(model_name='sdxl-base')

result = pipeline.transform(
    image="product.jpg",
    prompt="professional product photography, studio lighting, white background, sharp focus, commercial quality",
    strength=0.40,
    num_inference_steps=50,
)

result[0].save("product_enhanced.png")
```

---

## 💡 Tips for Best Results

### Resolution Guidelines
```python
# Input resolution can be anything, but:
# - SDXL works best with 1024×1024 input
# - Can handle 768×768 to 1536×1536
# - Outside this range: resize first

from PIL import Image

img = Image.open("input.jpg")

# Resize to optimal SDXL resolution
if img.width < 768 or img.width > 1536:
    img = img.resize((1024, 1024), Image.Resampling.LANCZOS)
    img.save("resized_input.jpg")
```

### Prompt Engineering for SDXL
```python
# SDXL responds better to:
# ✅ Detailed, descriptive prompts
# ✅ Quality keywords: "masterpiece", "8k uhd", "professional"
# ✅ Style keywords: "cinematic", "artstation", "unreal engine"
# ✅ Lighting keywords: "dramatic lighting", "golden hour"

good_prompt = """
masterpiece portrait, beautiful woman, flowing hair,
golden hour lighting, bokeh background, professional photography,
8k uhd, highly detailed, sharp focus, cinematic
"""

# ❌ SDXL doesn't need:
# - Short prompts (it handles long ones well)
# - Artist names (less effective than SD 1.5)
```

### Strength Settings
```python
# SDXL strength guidelines:
strength_guide = {
    0.2: "Minimal changes, enhance details only",
    0.35: "Light upscaling, preserve most of original",
    0.5: "Balanced transformation",
    0.65: "Significant changes, keep composition",
    0.8: "Major transformation",
    0.95: "Almost complete regeneration",
}

# For Base + Refiner:
base_strength = 0.75        # Base does main work
refiner_strength = 0.25     # Refiner adds polish
```

### Performance Optimization
```python
# Speed vs Quality tradeoffs:

# Fast mode (15-20 seconds)
result = pipeline.transform(
    image="input.jpg",
    prompt="your prompt",
    num_inference_steps=25,  # Fewer steps
    strength=0.5,
    guidance_scale=7.0,
)

# Quality mode (45-60 seconds)
result = pipeline.transform(
    image="input.jpg",
    prompt="your prompt",
    num_inference_steps=75,  # More steps
    strength=0.65,
    guidance_scale=8.5,
)

# Ultra quality with refiner (90-120 seconds)
# Use base (40 steps) + refiner (30 steps)
```

---

## 🔧 Advanced Techniques

### Base + Refiner Workflow (Optimal)
```python
from simple_image_to_image import ImageToImagePipeline

# Initialize both pipelines
base = ImageToImagePipeline(model_name='sdxl-base')
refiner = ImageToImagePipeline(model_name='sdxl-refiner')

# Same prompt for both
prompt = "epic fantasy castle, dramatic sky, detailed architecture, masterpiece"
negative = "blurry, low quality, distorted"

# Phase 1: Base (80% of denoising)
base_output = base.transform(
    image="input.jpg",
    prompt=prompt,
    negative_prompt=negative,
    strength=0.75,
    num_inference_steps=40,
    denoising_end=0.8,  # Stop at 80%
    guidance_scale=7.5,
    seed=123,
)

# Phase 2: Refiner (final 20%)
final_output = refiner.transform(
    image=base_output[0],
    prompt=prompt,
    negative_prompt=negative,
    strength=0.25,  # Light refinement
    num_inference_steps=30,
    guidance_scale=7.5,
    seed=123,  # Same seed
)

final_output[0].save("ultra_quality.png")
```

### Multi-Stage Enhancement
```python
# Stage 1: Composition with base
stage1 = pipeline.transform(
    image="input.jpg",
    prompt="your creative prompt",
    strength=0.85,
    num_inference_steps=40,
)

# Stage 2: Refinement with refiner
refiner = ImageToImagePipeline(model_name='sdxl-refiner')
stage2 = refiner.transform(
    image=stage1[0],
    prompt="enhance details, professional quality",
    strength=0.3,
    num_inference_steps=30,
)

# Stage 3: Final polish (optional)
stage3 = refiner.transform(
    image=stage2[0],
    prompt="ultra sharp, perfect details",
    strength=0.15,
    num_inference_steps=20,
)
```

### Batch High-Res Processing
```python
from pathlib import Path
from simple_image_to_image import ImageToImagePipeline

# Load pipeline once
pipeline = ImageToImagePipeline(model_name='sdxl-base')

# Process folder
input_folder = Path("input_images")
output_folder = Path("high_res_output")
output_folder.mkdir(exist_ok=True)

for img_path in input_folder.glob("*.jpg"):
    print(f"Processing {img_path.name}...")
    
    result = pipeline.transform(
        image=str(img_path),
        prompt="enhance quality, photorealistic, professional, 8k uhd",
        strength=0.4,
        num_inference_steps=50,
    )
    
    output_path = output_folder / f"hires_{img_path.name}"
    result[0].save(output_path)
    
print("✅ Batch processing complete!")
```

---

## 🆘 Troubleshooting

### Out of Memory (OOM) Error
```python
# Solution 1: Use fp16 (half precision)
# SDXL automatically uses fp16 on GPU

# Solution 2: Lower resolution
img = img.resize((768, 768))

# Solution 3: Fewer steps
num_inference_steps=25  # Instead of 50+

# Solution 4: Use base only (skip refiner)
pipeline = ImageToImagePipeline(model_name='sdxl-base')
```

### Slow Generation
```python
# SDXL is slower than SD 1.5, but you can:

# 1. Reduce steps
num_inference_steps=30  # Still good quality

# 2. Skip refiner for faster results
# Just use sdxl-base

# 3. Lower guidance (faster, less accurate to prompt)
guidance_scale=6.0  # Instead of 7.5-9.0

# 4. Use smaller resolution
# 768×768 instead of 1024×1024
```

### Quality Not Better Than SD 1.5
```python
# Checklist:
# ✅ Use proper prompts (detailed, quality keywords)
# ✅ Use 1024×1024 resolution (SDXL's native)
# ✅ Use enough steps (40-50 minimum)
# ✅ Use guidance_scale 7.5-8.5
# ✅ Use negative prompts
# ✅ Try base + refiner workflow

# Bad example (won't look good):
result = pipeline.transform(
    image="input.jpg",
    prompt="cat",  # Too short
    strength=0.2,  # Too low
    num_inference_steps=10,  # Too few
)

# Good example:
result = pipeline.transform(
    image="input.jpg",
    prompt="beautiful cat portrait, detailed fur, professional photography, sharp focus, bokeh background, 8k uhd",
    negative_prompt="blurry, low quality, distorted",
    strength=0.65,
    num_inference_steps=50,
    guidance_scale=7.5,
)
```

### Artifacts or Distortions
```python
# Add negative prompts
negative_prompt = """
blurry, low quality, distorted, ugly, bad anatomy,
malformed, mutation, extra limbs, jpeg artifacts,
watermark, text, signature
"""

# Increase guidance scale
guidance_scale=8.5

# Use more steps
num_inference_steps=75

# Lower strength if modifying too much
strength=0.5  # Instead of 0.9
```

---

## 📊 Base vs Refiner Comparison

| Aspect | Base Only | Base + Refiner |
|--------|-----------|----------------|
| **Quality** | High | Ultra High |
| **Speed** | ~30 seconds | ~60 seconds |
| **Details** | Good | Excellent |
| **Use Case** | Most tasks | Final deliverables |
| **VRAM** | ~8GB | ~16GB (sequential) |
| **When to Use** | Experiments, iterations | Final output, professional work |

---

## 🎓 Complete Example Script

```python
"""Complete high-resolution workflow with SDXL"""

from simple_image_to_image import ImageToImagePipeline
from PIL import Image

# Load image
input_path = "photo.jpg"
img = Image.open(input_path)

# Resize to optimal SDXL resolution if needed
if img.size != (1024, 1024):
    img = img.resize((1024, 1024), Image.Resampling.LANCZOS)
    img.save("resized_input.jpg")
    input_path = "resized_input.jpg"

# Define prompts
prompt = """
breathtaking mountain landscape, majestic peaks,
golden hour lighting, dramatic clouds, reflection in lake,
professional photography, highly detailed, 8k uhd,
sharp focus, vivid colors, masterpiece
"""

negative_prompt = """
blurry, low quality, distorted, ugly, jpeg artifacts,
watermark, text, signature, low resolution
"""

# Method 1: Base only (faster)
print("🎨 Generating with SDXL Base...")
base_pipeline = ImageToImagePipeline(model_name='sdxl-base')

result_base = base_pipeline.transform(
    image=input_path,
    prompt=prompt,
    negative_prompt=negative_prompt,
    strength=0.65,
    guidance_scale=7.5,
    num_inference_steps=50,
    seed=42,
)

result_base[0].save("result_base_only.png")
print("✅ Base result saved!")

# Method 2: Base + Refiner (best quality)
print("🎨 Generating with Base + Refiner...")

# Phase 1: Base
base_result = base_pipeline.transform(
    image=input_path,
    prompt=prompt,
    negative_prompt=negative_prompt,
    strength=0.75,
    guidance_scale=7.5,
    num_inference_steps=40,
    denoising_end=0.8,  # Stop at 80%
    seed=42,
)

# Phase 2: Refiner
print("✨ Refining details...")
refiner_pipeline = ImageToImagePipeline(model_name='sdxl-refiner')

result_refined = refiner_pipeline.transform(
    image=base_result[0],
    prompt=prompt,
    negative_prompt=negative_prompt,
    strength=0.25,
    guidance_scale=7.5,
    num_inference_steps=30,
    seed=42,
)

result_refined[0].save("result_base_plus_refiner.png")
print("✅ Refined result saved!")

print("\n📊 Comparison:")
print("- result_base_only.png (fast, good quality)")
print("- result_base_plus_refiner.png (slower, best quality)")
```

---

## 🎯 When to Use SDXL

### ✅ Use SDXL When:
- Need high resolution (1024×1024+)
- Want maximum detail and quality
- Working on final deliverables
- Need better text rendering
- Creating professional content
- Photorealistic results required

### ❌ Use SD 1.5/2.1 When:
- Quick iterations/experiments
- Limited VRAM (<8GB)
- Speed is critical
- 512×512 resolution is enough
- Using custom LoRAs (more available for 1.5)

---

## 📚 Learn More

- See [inpaint_hires_examples.py](inpaint_hires_examples.py) for complete examples
- Check [README.md](README.md) for full documentation
- Compare [Example 6-9](inpaint_hires_examples.py) for SDXL workflows

---

**Achieve Stunning High-Res Results! 🎨✨🚀**
