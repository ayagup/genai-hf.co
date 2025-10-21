# Image-to-Image Transformation Pipeline

A comprehensive image-to-image inference pipeline based on HuggingFace models for various transformation tasks including style transfer, enhancement, and controlled generation.

## 🌟 Features

- **Multiple Models**: Support for 15+ models including Stable Diffusion, SDXL, InstructPix2Pix, ControlNet
- **🆕 Inpainting (Inpaint+/Inpaint-)**: Selective editing with mask support for object removal, background change, and more
- **🆕 High-Resolution (SDXL)**: Native 1024×1024 generation with base + refiner workflow
- **ControlNet Integration**: Fine-grained control with 8 conditioning types (edge, depth, pose, etc.)
- **Multi-GPU Support**: Distribute inference across multiple GPUs
- **Batch Processing**: Transform multiple images efficiently
- **Easy-to-Use API**: Simple functions for common tasks
- **Memory Optimizations**: Attention slicing, xformers, CPU offload
- **Error Recovery**: Automatic retry logic for robust model downloads

## 📦 Installation

```bash
# Basic installation
pip install -r requirements.txt

# Optional: Install xformers for better performance (Linux/Windows)
pip install xformers

# Optional: Install ControlNet auxiliary tools
pip install controlnet-aux mediapipe
```

## 🚀 Quick Start

### Basic Image Transformation

```python
from simple_image_to_image import transform_image

# Transform an image with a text prompt
transform_image(
    image_path="input.jpg",
    prompt="oil painting in the style of Van Gogh, vibrant colors",
    negative_prompt="blurry, low quality",
    strength=0.75,
    guidance_scale=7.5,
    num_inference_steps=50,
    seed=42,
)
```

### Using Different Models

```python
from multi_gpu_image_to_image import transform_image, MultiGPUImageToImagePipeline

# List available models
MultiGPUImageToImagePipeline.list_models()

# Use specific model
transform_image(
    image_path="photo.jpg",
    prompt="professional studio photograph, perfect lighting",
    model_name='dreamlike-art',  # Photorealistic model
    strength=0.4,
    seed=42,
)

# InstructPix2Pix - edit with natural language
transform_image(
    image_path="photo.jpg",
    prompt="make it winter with snow",
    model_name='instruct-pix2pix',
    seed=42,
)
```

### 🎭 Inpainting: Selective Editing with Masks 🆕

```python
from simple_image_to_image import ImageToImagePipeline

# Inpaint+ mode: Change specific area (white in mask)
pipeline = ImageToImagePipeline(model_name='sd-inpaint')

result = pipeline.transform(
    image="photo.jpg",
    mask_image="mask.png",  # White = modify, Black = keep
    prompt="beautiful bouquet of flowers",
    invert_mask=False,  # Inpaint+ mode
    strength=0.99,
    seed=42,
)

result[0].save("flowers_added.png")

# Inpaint- mode: Keep subject, change background (inverted)
result = pipeline.transform(
    image="portrait.jpg",
    mask_image="face_mask.png",  # White = keep face
    prompt="fantasy forest background, magical",
    invert_mask=True,  # Inpaint- mode (INVERTED!)
    strength=0.99,
    seed=42,
)

result[0].save("background_changed.png")
```

📖 **[Read the Complete Inpainting Guide](INPAINTING_GUIDE.md)** - Learn mask creation, inpaint+/inpaint- modes, and advanced techniques.

### 🎨 High-Resolution with SDXL 🆕

```python
from simple_image_to_image import ImageToImagePipeline

# Method 1: SDXL Base only (fast, high quality)
pipeline = ImageToImagePipeline(model_name='sdxl-base')

result = pipeline.transform(
    image="input.jpg",
    prompt="masterpiece, ultra detailed, 8k uhd, professional photography",
    negative_prompt="blurry, low quality, distorted",
    strength=0.65,
    num_inference_steps=50,
    seed=42,
)

result[0].save("high_res_1024.png")

# Method 2: Base + Refiner (maximum quality)
base_pipeline = ImageToImagePipeline(model_name='sdxl-base')
refiner_pipeline = ImageToImagePipeline(model_name='sdxl-refiner')

# Phase 1: Base (80% of work)
base_result = base_pipeline.transform(
    image="input.jpg",
    prompt="breathtaking landscape, masterpiece, 8k uhd",
    strength=0.75,
    num_inference_steps=40,
    denoising_end=0.8,  # Stop at 80%
    seed=42,
)

# Phase 2: Refiner (final 20% polish)
final_result = refiner_pipeline.transform(
    image=base_result[0],
    prompt="breathtaking landscape, masterpiece, 8k uhd",
    strength=0.25,
    num_inference_steps=30,
    seed=42,
)

final_result[0].save("ultra_quality_1024.png")
```

📖 **[Read the Complete High-Res Guide](HIGH_RES_GUIDE.md)** - Learn SDXL workflows, base+refiner, and optimization techniques.

### ControlNet for Precise Control

```python
from controlnet_image_to_image import controlnet_transform

# Edge-guided generation
controlnet_transform(
    image_path="input.jpg",
    prompt="beautiful fantasy landscape, digital art",
    controlnet_type='canny',  # Preserves edges
    controlnet_conditioning_scale=1.0,
    seed=42,
)

# Depth-guided generation
controlnet_transform(
    image_path="photo.jpg",
    prompt="futuristic cyberpunk city, neon lights",
    controlnet_type='depth',  # Preserves depth
    controlnet_conditioning_scale=0.8,
    seed=42,
)
```

### Batch Processing

```python
from multi_gpu_image_to_image import batch_transform_images

# Transform all images in a directory
batch_transform_images(
    input_dir="./input_images/",
    output_dir="./output_transformed/",
    prompt="digital art, highly detailed, trending on artstation",
    model_name='openjourney',
    strength=0.7,
    guidance_scale=7.5,
    num_inference_steps=50,
    seed=42,
)
```

## 📚 Available Models

### Standard Image-to-Image

| Model | Description | Use Case |
|-------|-------------|----------|
| `sd-v1-5` | Stable Diffusion 1.5 | General purpose |
| `sd-v2-1` | Stable Diffusion 2.1 | Better quality |
| `sdxl-base` | SDXL Base 1.0 | **High-res 1024×1024** |
| `sdxl-refiner` | SDXL Refiner | **Detail enhancement** |
| `dreamlike-art` | Dreamlike Photoreal | Photorealistic |
| `openjourney` | OpenJourney | Artistic style |

### Inpainting (Mask-Based Editing) 🆕

| Model | Description | Use Case |
|-------|-------------|----------|
| `sd-inpaint` | SD 1.5 Inpainting | **Selective editing with masks** |
| `sd-2-inpaint` | SD 2.1 Inpainting | **Better quality inpainting** |

**What is Inpainting?** Modify specific parts of an image while keeping other parts unchanged using a mask.
- **Inpaint+ mode**: White in mask = modify, Black = keep
- **Inpaint- mode**: White in mask = keep, Black = modify

📖 **[Read the Complete Inpainting Guide](INPAINTING_GUIDE.md)**

### InstructPix2Pix

| Model | Description | Use Case |
|-------|-------------|----------|
| `instruct-pix2pix` | Text-guided editing | Natural language edits |

**Examples:**
- "make it winter with snow"
- "turn into a watercolor painting"
- "add a sunset in the background"
- "make the person smile"

### ControlNet Models

| Type | Description | Best For |
|------|-------------|----------|
| `canny` | Edge detection | Line art, outlines |
| `depth` | Depth map | Spatial structure |
| `openpose` | Human pose | Character poses |
| `scribble` | Sketch input | Hand-drawn sketches |
| `mlsd` | Line segments | Architecture |
| `hed` | Soft edges | Natural edges |
| `normal` | Normal map | Surface details |
| `seg` | Segmentation | Object boundaries |

## 🎨 Use Cases & Examples

### 1. Artistic Style Transfer

Transform photos into various art styles:

```python
from simple_image_to_image import transform_image

# Van Gogh style
transform_image(
    image_path="landscape.jpg",
    prompt="oil painting by Van Gogh, starry night style, swirling brushstrokes",
    strength=0.8,
    seed=42,
)

# Anime style
transform_image(
    image_path="portrait.jpg",
    prompt="anime style illustration, studio ghibli, vibrant colors",
    strength=0.85,
    seed=42,
)
```

### 2. Inpainting: Object Removal & Background Change 🆕

Remove objects or change backgrounds selectively:

```python
from simple_image_to_image import ImageToImagePipeline

# Remove unwanted object
pipeline = ImageToImagePipeline(model_name='sd-inpaint')

result = pipeline.transform(
    image="photo_with_person.jpg",
    mask_image="person_mask.png",  # White on person
    prompt="empty space, natural background, seamless",
    invert_mask=False,  # Inpaint+ mode
    strength=0.99,
)

result[0].save("person_removed.png")

# Change background (keep subject)
result = pipeline.transform(
    image="portrait.jpg",
    mask_image="subject_mask.png",  # White on subject
    prompt="beautiful sunset beach, golden hour, bokeh",
    invert_mask=True,  # Inpaint- mode (keep white area)
    strength=0.99,
)

result[0].save("new_background.png")
```

📖 **[See 10 Complete Inpainting Examples](inpaint_hires_examples.py)**

### 3. High-Resolution Upscaling with SDXL 🆕

Upscale images to 1024×1024 with enhanced details:

```python
from simple_image_to_image import ImageToImagePipeline

# Upscale with SDXL
pipeline = ImageToImagePipeline(model_name='sdxl-base')

result = pipeline.transform(
    image="low_res_512.jpg",
    prompt="enhance details, sharp, high quality, photorealistic, 8k uhd",
    negative_prompt="blurry, low quality, distorted",
    strength=0.35,  # Low strength to preserve original
    num_inference_steps=50,
)

result[0].save("upscaled_1024.png")
```

📖 **[See 10 Complete SDXL Examples](inpaint_hires_examples.py)**

### 4. Photo Enhancement

Enhance photo quality subtly:

```python
# Professional photography look
transform_image(
    image_path="photo.jpg",
    prompt="professional photography, perfect lighting, sharp details, 8k uhd",
    negative_prompt="blurry, low quality, noisy",
    strength=0.3,  # Low strength for subtle changes
    model_name='dreamlike-art',
    seed=42,
)

# High-res enhancement with SDXL 🆕
from simple_image_to_image import ImageToImagePipeline

pipeline = ImageToImagePipeline(model_name='sdxl-base')
result = pipeline.transform(
    image="portrait.jpg",
    prompt="professional studio portrait, perfect skin, dramatic lighting, 8k uhd",
    negative_prompt="blurry, low quality, distorted",
    strength=0.45,
    guidance_scale=8.0,
    num_inference_steps=75,
)
result[0].save("enhanced_portrait_1024.png")
```

### 5. Scene Transformation

Change seasons, time of day, weather:

```python
# Make it winter
transform_image(
    image_path="summer_scene.jpg",
    prompt="beautiful winter scene with snow, cold atmosphere, winter wonderland",
    strength=0.7,
    seed=42,
)

# Sunset lighting
transform_image(
    image_path="daytime.jpg",
    prompt="golden hour sunset, warm orange lighting, dramatic sky",
    strength=0.5,
    seed=42,
)
```

### 4. Architectural Visualization

Transform architectural photos:

```python
# Modern style
transform_image(
    image_path="building.jpg",
    prompt="modern architecture, glass and steel, contemporary design",
    strength=0.6,
    seed=42,
)

# With ControlNet for precision
from controlnet_image_to_image import controlnet_transform

controlnet_transform(
    image_path="building.jpg",
    prompt="futuristic architecture, sci-fi building, neon accents",
    controlnet_type='mlsd',  # Preserves lines
    controlnet_conditioning_scale=1.2,
    seed=42,
)
```

### 5. Character/Portrait Transformation

```python
# Fantasy character
transform_image(
    image_path="portrait.jpg",
    prompt="fantasy character, elf warrior, detailed armor, magical",
    strength=0.8,
    seed=42,
)

# Using pose control
from controlnet_image_to_image import controlnet_transform

controlnet_transform(
    image_path="person.jpg",
    prompt="superhero character, dynamic pose, comic book style",
    controlnet_type='openpose',  # Preserves pose
    seed=42,
)
```

### 6. Sketch to Image

Convert sketches to realistic images:

```python
from controlnet_image_to_image import controlnet_transform

controlnet_transform(
    image_path="sketch.jpg",
    prompt="professional digital illustration, detailed, concept art, trending on artstation",
    controlnet_type='scribble',
    controlnet_conditioning_scale=1.5,
    num_inference_steps=50,
    seed=42,
)
```

## ⚙️ Advanced Configuration

### Understanding Key Parameters

#### `strength` (0.0 - 1.0)
How much to transform the input image:
- **0.0**: No change (output = input)
- **0.3-0.4**: Subtle enhancement (keep most details)
- **0.5-0.7**: Moderate transformation (balanced)
- **0.8-1.0**: Dramatic change (heavily altered)

```python
# Subtle enhancement
transform_image(image, prompt, strength=0.3)

# Dramatic transformation
transform_image(image, prompt, strength=0.9)
```

#### `guidance_scale` (1.0 - 20.0)
How closely to follow the prompt:
- **1.0-5.0**: Creative interpretation
- **7.0-9.0**: Balanced (recommended)
- **10.0-15.0**: Very literal
- **15.0+**: May oversaturate

```python
# Creative
transform_image(image, prompt, guidance_scale=5.0)

# Literal
transform_image(image, prompt, guidance_scale=12.0)
```

#### `num_inference_steps`
Quality vs speed tradeoff:
- **20-30**: Fast, lower quality
- **50**: Balanced (recommended)
- **75-100**: High quality, slower

```python
# Fast preview
transform_image(image, prompt, num_inference_steps=25)

# High quality
transform_image(image, prompt, num_inference_steps=75)
```

#### `controlnet_conditioning_scale` (0.0 - 2.0)
ControlNet influence strength:
- **0.5**: Weak guidance
- **1.0**: Normal (recommended)
- **1.5-2.0**: Strong guidance

```python
controlnet_transform(
    image, 
    prompt, 
    controlnet_conditioning_scale=1.2  # Stronger edge preservation
)
```

### Memory Optimization

For systems with limited VRAM:

```python
from simple_image_to_image import ImageToImagePipeline

pipeline = ImageToImagePipeline(
    model_name='sd-img2img',
    torch_dtype=torch.float16,  # Half precision
    enable_attention_slicing=True,  # Reduce memory
    enable_cpu_offload=True,  # Offload to CPU
)
```

### Multi-GPU Configuration

```python
from multi_gpu_image_to_image import MultiGPUImageToImagePipeline

pipeline = MultiGPUImageToImagePipeline(
    model_name='sd-v2-1',
    device_ids=[0, 1],  # Use GPUs 0 and 1
    enable_xformers=True,  # Enable for speed
)
```

### Reproducible Results

Always use the same seed:

```python
transform_image(
    image_path="input.jpg",
    prompt="digital art",
    seed=42,  # Same seed = same result
    num_images=3,  # Generate 3 variations with same seed
)
```

## 🎯 Best Practices

### 1. Writing Good Prompts

**✅ Good Prompts:**
```python
# Specific and descriptive
"oil painting by Van Gogh, starry night style, swirling brushstrokes, vibrant blues and yellows"

# Include quality terms
"professional photography, sharp details, perfect lighting, 8k uhd, award winning"

# Art style references
"digital art, concept art, trending on artstation, highly detailed, fantasy"
```

**❌ Avoid:**
```python
# Too vague
"make it pretty"

# Contradictory
"realistic anime style"  # Choose one

# Overly complex
"turn this into a painting but also realistic and anime and cartoon style"  # Too many styles
```

### 2. Using Negative Prompts

Always specify what to avoid:

```python
negative_prompt="blurry, low quality, distorted, deformed, ugly, bad anatomy, watermark, signature, text"
```

### 3. Choosing the Right Model

- **Style transfer**: `sd-v1-5`, `openjourney`
- **Photo enhancement**: `dreamlike-art`, `sd-v2-1`
- **Quick edits**: `instruct-pix2pix`
- **Precise control**: ControlNet models

### 4. Strength Guidelines

| Task | Recommended Strength |
|------|---------------------|
| Photo enhancement | 0.2 - 0.4 |
| Style transfer | 0.6 - 0.8 |
| Complete transformation | 0.8 - 1.0 |
| Subtle adjustments | 0.1 - 0.3 |

### 5. Performance Tips

```python
# Faster inference
- Lower num_inference_steps (30-40)
- Use torch.float16
- Enable xformers
- Use smaller models (sd-v1-5 vs sdxl)

# Better quality
- Higher num_inference_steps (75-100)
- Higher guidance_scale (9-12)
- Use SDXL models
- Generate multiple variations
```

## 🔧 Troubleshooting

### Out of Memory (CUDA OOM)

```python
# Enable memory optimizations
pipeline = ImageToImagePipeline(
    enable_attention_slicing=True,
    enable_cpu_offload=True,
)

# Or reduce image size
from PIL import Image
img = Image.open("large_image.jpg")
img = img.resize((512, 512))
```

### Poor Quality Output

```python
# Increase steps
num_inference_steps=75

# Adjust strength (may be too high or too low)
strength=0.65

# Better prompts
prompt="detailed, high quality, professional, sharp"
negative_prompt="blurry, low quality, distorted"
```

### Too Different from Input

```python
# Lower strength
strength=0.4

# Use ControlNet for structure preservation
controlnet_transform(
    image,
    prompt,
    controlnet_type='canny',  # Preserves edges
)
```

## 📊 Model Comparison

### Quality Test Results

Testing the same image with prompt: "professional digital art"

| Model | Quality | Speed | Memory | Best For |
|-------|---------|-------|--------|----------|
| sd-v1-5 | ⭐⭐⭐⭐ | Fast | Low | General use |
| sd-v2-1 | ⭐⭐⭐⭐⭐ | Medium | Medium | High quality |
| sdxl-refiner | ⭐⭐⭐⭐⭐ | Slow | High | Detail enhancement |
| dreamlike-art | ⭐⭐⭐⭐⭐ | Medium | Medium | Photorealistic |
| openjourney | ⭐⭐⭐⭐ | Fast | Low | Artistic |
| instruct-pix2pix | ⭐⭐⭐⭐ | Fast | Low | Quick edits |

## 🎓 Examples Gallery

See the `examples/` directory for:
- Style transfer examples
- Enhancement before/after
- ControlNet demonstrations
- Batch processing results
- Creative transformations

## 📝 API Reference

### `transform_image()`

Simple function for basic transformations.

**Parameters:**
- `image_path` (str): Input image path
- `prompt` (str): Transformation prompt
- `output_dir` (str): Output directory
- `model_name` (str): Model to use
- `negative_prompt` (str): Negative prompt
- `strength` (float): Transformation strength
- `guidance_scale` (float): Prompt adherence
- `num_inference_steps` (int): Quality steps
- `num_images` (int): Number of outputs
- `seed` (int): Random seed

**Returns:** List of output paths

### `controlnet_transform()`

ControlNet-based transformation.

**Parameters:**
- `image_path` (str): Input image
- `prompt` (str): Text prompt
- `controlnet_type` (str): ControlNet type
- `output_dir` (str): Output directory
- `controlnet_conditioning_scale` (float): Control strength
- `num_inference_steps` (int): Quality steps
- `guidance_scale` (float): Prompt adherence
- `num_images` (int): Number of outputs
- `seed` (int): Random seed

**Returns:** List of output paths

### `batch_transform_images()`

Batch process multiple images.

**Parameters:**
- `input_dir` (str): Input directory
- `output_dir` (str): Output directory
- `prompt` (str): Transformation prompt
- `model_name` (str): Model to use
- Additional parameters from `transform_image()`

**Returns:** Dictionary mapping inputs to outputs

## 📚 Additional Documentation

### Comprehensive Guides
- **[INPAINTING_GUIDE.md](INPAINTING_GUIDE.md)** - Complete guide to inpaint+ and inpaint- modes, mask creation, and advanced techniques
- **[HIGH_RES_GUIDE.md](HIGH_RES_GUIDE.md)** - SDXL workflows, base+refiner usage, optimization tips

### Example Scripts
- **[examples.py](examples.py)** - 15 basic examples covering all model types
- **[inpaint_hires_examples.py](inpaint_hires_examples.py)** - 10 advanced examples for inpainting and high-resolution generation

### Troubleshooting & Setup
- **[TROUBLESHOOTING.md](TROUBLESHOOTING.md)** - Fix HTTP 500 errors and download issues
- **[KAGGLE_SETUP.md](KAGGLE_SETUP.md)** - Setup instructions for Kaggle notebooks
- **[QUICKSTART.md](QUICKSTART.md)** - 5-minute getting started guide

## 🤝 Contributing

Feel free to:
- Add new models
- Improve preprocessing
- Add more examples
- Optimize performance

## 📄 License

This project uses models from HuggingFace with their respective licenses.

## 🙏 Acknowledgments

- Stable Diffusion by Stability AI
- Stable Diffusion XL by Stability AI
- ControlNet by Lvmin Zhang
- InstructPix2Pix by Tim Brooks
- HuggingFace Diffusers team

---

**Happy Transforming! 🎨✨**
