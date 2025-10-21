# Text-to-Image Generation Pipeline

Multi-GPU text-to-image generation pipeline based on HuggingFace Diffusers models. Generate stunning images from text prompts using Stable Diffusion, SDXL, and other state-of-the-art models.

## Features

- 🎨 Multiple pre-configured models (SD 2.1, SDXL, DreamShaper, Realistic Vision)
- 🚀 GPU-optimized with attention slicing and VAE slicing
- 📦 Batch processing for multiple prompts
- 🎲 Reproducible generation with seed control
- 🖼️ Flexible resolution support (512x512 to 1024x1024+)
- ⚙️ Fine-grained control over quality and style
- 💾 JSON metadata export
- 🌐 Support for negative prompts
- 📊 Detailed generation statistics

## Available Models

| Model | Description | Size | Resolution | Speed | Quality |
|-------|-------------|------|------------|-------|---------|
| `sd-2-1` | Stable Diffusion 2.1 | ~5GB | 512x512 | Fast | High (default) |
| `sd-2-1-base` | SD 2.1 Base | ~5GB | 512x512 | Very Fast | Good |
| `sd-xl-1.0` | SDXL 1.0 | ~7GB | 1024x1024 | Medium | Excellent |
| `sd-xl-turbo` | SDXL Turbo | ~7GB | 512x512 | Very Fast | Good |
| `playground-v2` | Playground v2 | ~7GB | 1024x1024 | Medium | Excellent |
| `dreamshaper` | DreamShaper 8 | ~5GB | 512x512 | Fast | High |
| `realistic-vision` | Realistic Vision v5.1 | ~5GB | 512x512 | Fast | High |

### Model Comparison

**Stable Diffusion 2.1**: Best all-around model for general use. Fast and high quality.

**SDXL 1.0**: Best quality, especially for detailed images at 1024x1024. Slower but worth it.

**SDXL Turbo**: Ultra-fast generation (4-8 steps) with good quality. Perfect for rapid iteration.

**Playground v2**: Excellent for aesthetic, vibrant, and artistic images.

**DreamShaper**: Versatile artistic style with great detail. Popular community model.

**Realistic Vision**: Best for photorealistic images. Excellent for portraits and scenes.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- PyTorch >= 2.0.0
- Diffusers >= 0.25.0
- CUDA-capable GPU with 6GB+ VRAM (recommended)

## Quick Start

### 1. Simple Generation (Easiest)

Generate an image from a prompt:

```bash
python simple_text_to_image.py --prompt "a beautiful sunset over mountains"
```

Output: `generated_image.png`

### 2. Multi-GPU Generation (Best Quality)

Use advanced models and settings:

```bash
python multi_gpu_text_to_image.py \
  --prompt "a detailed portrait of a cat" \
  --model sd-xl-1.0 \
  --width 1024 --height 1024
```

### 3. Batch Processing (Multiple Prompts)

Generate images from multiple prompts:

```bash
python batch_text_to_image.py \
  --prompts "a cat" "a dog" "a bird" "a fish"
```

## Usage Examples

### Basic Generation

```bash
# Simple generation with default settings
python simple_text_to_image.py --prompt "a fantasy castle in the clouds"

# High quality with more steps
python simple_text_to_image.py \
  --prompt "a detailed oil painting of a forest" \
  --steps 100

# Different resolution
python simple_text_to_image.py \
  --prompt "a wide landscape panorama" \
  --width 768 --height 512

# Reproducible with seed
python simple_text_to_image.py \
  --prompt "a cosmic nebula" \
  --seed 42
```

### Advanced Generation

```bash
# Use SDXL for best quality
python multi_gpu_text_to_image.py \
  --prompt "a photorealistic portrait of a person" \
  --model sd-xl-1.0 \
  --width 1024 --height 1024 \
  --steps 50

# Ultra-fast with SDXL Turbo (4 steps!)
python multi_gpu_text_to_image.py \
  --prompt "a futuristic city" \
  --model sd-xl-turbo \
  --steps 4 \
  --guidance 0

# Photorealistic with Realistic Vision
python multi_gpu_text_to_image.py \
  --prompt "a photo of a sunset over the ocean" \
  --model realistic-vision \
  --steps 50

# Artistic with DreamShaper
python multi_gpu_text_to_image.py \
  --prompt "a magical forest with glowing mushrooms" \
  --model dreamshaper
```

### Using Negative Prompts

```bash
# Avoid unwanted elements
python simple_text_to_image.py \
  --prompt "a portrait of a person smiling" \
  --negative "blurry, distorted, low quality, ugly, deformed"

# Better hands and faces
python multi_gpu_text_to_image.py \
  --prompt "a person waving hello" \
  --negative "bad hands, mutated hands, missing fingers, extra fingers"

# Photorealistic without artifacts
python multi_gpu_text_to_image.py \
  --prompt "a photo of a cityscape" \
  --model realistic-vision \
  --negative "painting, drawing, illustration, digital art, cartoon"
```

### Batch Processing

```bash
# Generate from command-line prompts
python batch_text_to_image.py \
  --prompts "a cat" "a dog" "a bird" "a fish"

# Generate from file (one prompt per line)
python batch_text_to_image.py --prompts-file prompts.txt

# Batch with SDXL
python batch_text_to_image.py \
  --prompts-file prompts.txt \
  --model sd-xl-1.0 \
  --width 1024 --height 1024

# Reproducible batch with seeds
python batch_text_to_image.py \
  --prompts "landscape" "portrait" "abstract" \
  --seed-start 42

# Batch with negative prompt
python batch_text_to_image.py \
  --prompts-file prompts.txt \
  --negative "low quality, blurry, watermark"
```

### Save Metadata

```bash
# Save generation parameters to JSON
python multi_gpu_text_to_image.py \
  --prompt "a space station orbiting Earth" \
  --save-metadata \
  --seed 12345
```

### List Available Models

```bash
python multi_gpu_text_to_image.py --list-models
```

## Python API

### Simple Generation

```python
from simple_text_to_image import generate_image

# Generate an image
image = generate_image(
    prompt="a beautiful landscape with mountains and a lake",
    model_name="stabilityai/stable-diffusion-2-1",
    num_inference_steps=50,
    guidance_scale=7.5,
    width=512,
    height=512,
    seed=42
)

# Image is automatically saved to output_path
```

### Multi-GPU Generation

```python
from multi_gpu_text_to_image import generate_image_multi_gpu

# Generate with SDXL
image = generate_image_multi_gpu(
    prompt="a detailed portrait of a cat wearing a crown",
    model_id="sd-xl-1.0",
    output_path="cat_portrait.png",
    negative_prompt="blurry, low quality",
    num_inference_steps=50,
    guidance_scale=7.5,
    width=1024,
    height=1024,
    seed=42,
    save_metadata=True
)

print(f"Generated image size: {image.size}")
```

### Batch Generation

```python
from batch_text_to_image import batch_generate_images

# Generate multiple images
prompts = [
    "a cat playing piano",
    "a dog reading a book",
    "a bird singing on a tree",
    "a fish swimming in the ocean"
]

results = batch_generate_images(
    prompts=prompts,
    model_name="stabilityai/stable-diffusion-2-1",
    output_dir="my_images",
    num_inference_steps=50,
    guidance_scale=7.5,
    seed_start=100
)

# Access results
print(f"Successful: {results['summary']['successful']}")
print(f"Average time: {results['summary']['average_generation_time']:.2f}s")
```

## Output Format

### Generated Images

Images are saved as PNG files with high quality:
- Default: `generated_image.png`
- Batch: `image_001_prompt_text.png`, `image_002_prompt_text.png`, etc.

### JSON Metadata

```json
{
  "prompt": "a beautiful sunset over mountains",
  "negative_prompt": "low quality, blurry",
  "model": "stabilityai/stable-diffusion-2-1",
  "timestamp": "2024-01-15 10:30:00",
  "resolution": {
    "width": 512,
    "height": 512
  },
  "num_inference_steps": 50,
  "guidance_scale": 7.5,
  "seed": 42,
  "generation_time_seconds": 15.4,
  "output_path": "generated_image.png"
}
```

## Model Selection Guide

### Choose SD 2.1 if:
- You want balanced speed and quality
- Working with 512x512 resolution
- Need reliable, consistent results
- **Default choice for most use cases**

### Choose SDXL 1.0 if:
- You want the highest quality
- Need 1024x1024 or larger images
- Have powerful GPU (8GB+ VRAM)
- Quality is more important than speed

### Choose SDXL Turbo if:
- Speed is critical (4-8 steps)
- Need rapid iteration
- Prototyping or experimentation
- Real-time generation

### Choose DreamShaper if:
- Want artistic, stylized images
- Need versatile style range
- Community-tested quality
- Balanced performance

### Choose Realistic Vision if:
- Need photorealistic images
- Generating portraits or people
- Realistic scenes and environments
- Best photorealism model

### Choose Playground v2 if:
- Want aesthetic, vibrant images
- Need high-quality artistic style
- 1024x1024 resolution
- Social media content

## Command-Line Options

### simple_text_to_image.py

```
--prompt TEXT         Text prompt (required)
--negative TEXT       Negative prompt
--model NAME          Model name (default: stabilityai/stable-diffusion-2-1)
--output PATH         Output path (default: generated_image.png)
--steps INT           Inference steps (default: 50)
--guidance FLOAT      Guidance scale (default: 7.5)
--width INT           Image width (default: 512)
--height INT          Image height (default: 512)
--seed INT            Random seed
```

### multi_gpu_text_to_image.py

```
--prompt TEXT         Text prompt (required)
--negative TEXT       Negative prompt
--model NAME          Model identifier (default: sd-2-1)
--custom-model NAME   Custom HuggingFace model
--output PATH         Output path (default: generated_image.png)
--steps INT           Inference steps (default: 50)
--guidance FLOAT      Guidance scale (default: 7.5)
--width INT           Image width (default: 512)
--height INT          Image height (default: 512)
--seed INT            Random seed
--save-metadata       Save metadata to JSON
--metadata-json PATH  JSON output path
--list-models         List available models
```

### batch_text_to_image.py

```
--prompts-file FILE   File with prompts (one per line)
--prompts TEXT [...]  List of prompts
--negative TEXT       Negative prompt for all
--model NAME          Model name (default: stabilityai/stable-diffusion-2-1)
--output-dir DIR      Output directory (default: batch_generated)
--steps INT           Inference steps (default: 50)
--guidance FLOAT      Guidance scale (default: 7.5)
--width INT           Image width (default: 512)
--height INT          Image height (default: 512)
--seed-start INT      Starting seed (increments)
--no-json            Don't save JSON results
```

## Performance Tips

### Memory Optimization

1. **Use 512x512 for most models**:
```bash
python simple_text_to_image.py --prompt "..." --width 512 --height 512
```

2. **Use smaller models for limited VRAM**:
```bash
python multi_gpu_text_to_image.py --prompt "..." --model sd-2-1-base
```

3. **Reduce steps if needed** (minimum 20-30):
```bash
python simple_text_to_image.py --prompt "..." --steps 30
```

### Speed Optimization

1. **Use SDXL Turbo for fastest results**:
```bash
python multi_gpu_text_to_image.py \
  --prompt "..." \
  --model sd-xl-turbo \
  --steps 4
```

2. **Reduce inference steps**:
```bash
python simple_text_to_image.py --prompt "..." --steps 25
```

3. **Use SD 2.1 Base for faster generation**:
```bash
python multi_gpu_text_to_image.py --prompt "..." --model sd-2-1-base
```

### Quality Optimization

1. **Use more inference steps** (50-100):
```bash
python simple_text_to_image.py --prompt "..." --steps 100
```

2. **Use SDXL for best quality**:
```bash
python multi_gpu_text_to_image.py \
  --prompt "..." \
  --model sd-xl-1.0 \
  --width 1024 --height 1024 \
  --steps 50
```

3. **Fine-tune guidance scale** (7-12):
```bash
python simple_text_to_image.py --prompt "..." --guidance 10
```

4. **Use negative prompts**:
```bash
python simple_text_to_image.py \
  --prompt "a portrait" \
  --negative "blurry, low quality, distorted, deformed"
```

## Troubleshooting

### Out of Memory Error

**Problem**: CUDA out of memory
**Solutions**:
1. Reduce resolution: `--width 512 --height 512`
2. Use smaller model: `--model sd-2-1-base`
3. Reduce steps: `--steps 25`
4. Close other applications using GPU
5. Restart Python kernel to clear memory

### Poor Image Quality

**Problem**: Generated images don't match prompt or look bad
**Solutions**:
1. Increase steps: `--steps 75` or `--steps 100`
2. Use better model: `--model sd-xl-1.0` or `--model realistic-vision`
3. Add negative prompt: `--negative "low quality, blurry, distorted"`
4. Adjust guidance: Try `--guidance 9` or `--guidance 11`
5. Refine your prompt (be more descriptive)

### Slow Generation

**Problem**: Generation takes too long
**Solutions**:
1. Use turbo model: `--model sd-xl-turbo --steps 4`
2. Reduce steps: `--steps 25`
3. Use faster model: `--model sd-2-1-base`
4. Reduce resolution: `--width 512 --height 512`

### Model Download Issues

**Problem**: Model fails to download
**Solutions**:
```bash
# Pre-download model
python -c "from diffusers import StableDiffusionPipeline; StableDiffusionPipeline.from_pretrained('stabilityai/stable-diffusion-2-1')"

# Check internet connection
# Check HuggingFace Hub status
# Try different model
```

### Import Errors

**Problem**: `ModuleNotFoundError`
**Solutions**:
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade

# Verify installations
python -c "import torch; print(torch.__version__)"
python -c "import diffusers; print(diffusers.__version__)"
```

## GPU Requirements

### Minimum

- 6GB VRAM (e.g., GTX 1060 6GB, RTX 2060)
- CUDA 11.0+
- Model: sd-2-1-base
- Resolution: 512x512
- Steps: 25-30

### Recommended

- 8GB+ VRAM (e.g., RTX 3060, RTX 2070)
- CUDA 11.8+
- Model: sd-2-1, dreamshaper, realistic-vision
- Resolution: 512x512 or 768x512
- Steps: 50

### Optimal

- 12GB+ VRAM (e.g., RTX 3080, RTX 4070)
- CUDA 12.0+
- Model: sd-xl-1.0, playground-v2
- Resolution: 1024x1024
- Steps: 50-75

### CPU Generation

CPU generation is possible but **very slow** (50-100x slower than GPU):
- Expect 5-10 minutes per image
- Only recommended for testing
- Use minimal steps (20-25)
- Use smaller models (sd-2-1-base)

## Prompt Engineering Tips

### Good Prompts

1. **Be specific and descriptive**:
   - ❌ "a cat"
   - ✅ "a fluffy orange cat with green eyes sitting on a windowsill"

2. **Include style and quality keywords**:
   - "detailed", "high quality", "photorealistic", "8k", "masterpiece"
   - "oil painting", "digital art", "cinematic lighting"

3. **Specify composition**:
   - "close-up portrait", "wide landscape", "aerial view"
   - "centered composition", "rule of thirds"

4. **Use artist names** (if desired):
   - "in the style of Van Gogh"
   - "Greg Rutkowski style"

### Effective Negative Prompts

Common negative prompts for quality:
```
low quality, blurry, pixelated, jpeg artifacts, watermark, text, logo, distorted, deformed, ugly, bad anatomy
```

For portraits/people:
```
bad hands, mutated hands, missing fingers, extra fingers, fused fingers, bad anatomy, bad proportions, malformed limbs
```

For photorealism:
```
painting, drawing, illustration, cartoon, anime, cgi, 3d render, digital art
```

### Example Prompts

**Portrait**:
```
"a detailed portrait of a young woman with long flowing hair, soft natural lighting, 
gentle smile, photorealistic, 8k, high quality, sharp focus"

Negative: "blurry, low quality, distorted, bad anatomy, cartoon"
```

**Landscape**:
```
"a breathtaking mountain landscape at sunset, golden hour lighting, dramatic clouds, 
crystal clear lake reflection, highly detailed, cinematic, 8k"

Negative: "low quality, blurry, oversaturated"
```

**Fantasy**:
```
"a magical fantasy castle on a floating island in the clouds, glowing windows, 
waterfalls flowing down, surrounded by flying dragons, epic scene, detailed, 
concept art style"

Negative: "low quality, blurry, modern buildings"
```

**Abstract**:
```
"abstract fluid art, swirling colors of blue and gold, organic shapes, 
high contrast, modern art, 8k, vibrant"

Negative: "realistic, photographic, low quality"
```

## Parameters Explained

### num_inference_steps (20-100)
- **20-30**: Fast but lower quality
- **40-50**: Good balance (recommended)
- **75-100**: Best quality but slower
- **4-8**: Only for SDXL Turbo

### guidance_scale (0-20)
- **0-5**: More creative, less accurate to prompt
- **7-9**: Balanced (recommended)
- **10-15**: Very accurate to prompt, less creative
- **15+**: May over-saturate or distort

### Resolution
- **512x512**: Standard SD 2.1, fastest
- **768x512** or **512x768**: Landscape/portrait
- **1024x1024**: SDXL models, best quality
- Higher resolutions need more VRAM

### Seed
- **None**: Random each time
- **Fixed number**: Reproducible results
- Same seed + same parameters = same image

## Use Cases

### Digital Art Creation

```bash
python multi_gpu_text_to_image.py \
  --prompt "a surreal dreamscape with floating islands" \
  --model dreamshaper \
  --steps 75
```

### Photorealistic Images

```bash
python multi_gpu_text_to_image.py \
  --prompt "a professional photo of a modern kitchen" \
  --model realistic-vision \
  --negative "painting, illustration, cartoon"
```

### Concept Art

```bash
python multi_gpu_text_to_image.py \
  --prompt "a futuristic sci-fi city with flying cars" \
  --model sd-xl-1.0 \
  --width 1024 --height 768
```

### Social Media Content

```bash
python multi_gpu_text_to_image.py \
  --prompt "vibrant colorful abstract pattern" \
  --model playground-v2 \
  --width 1024 --height 1024
```

### Rapid Prototyping

```bash
python multi_gpu_text_to_image.py \
  --prompt "product design for a modern chair" \
  --model sd-xl-turbo \
  --steps 4
```

## License

This pipeline uses models and code from:
- HuggingFace Diffusers (Apache 2.0)
- PyTorch (BSD)
- Stable Diffusion (CreativeML Open RAIL-M)
- SDXL (CreativeML Open RAIL++-M)

**Important**: Generated images may have usage restrictions depending on the model used. Check individual model licenses on HuggingFace.

## Citation

If you use Stable Diffusion models:
```bibtex
@InProceedings{Rombach_2022_CVPR,
    author    = {Rombach, Robin and Blattmann, Andreas and Lorenz, Dominik and Esser, Patrick and Ommer, Bj\"orn},
    title     = {High-Resolution Image Synthesis With Latent Diffusion Models},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2022},
    pages     = {10684-10695}
}
```

If you use SDXL models:
```bibtex
@misc{podell2023sdxl,
    title={SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis}, 
    author={Dustin Podell and Zion English and Kyle Lacey and Andreas Blattmann and Tim Dockhorn and Jonas Müller and Joe Penna and Robin Rombach},
    year={2023},
    eprint={2307.01952},
    archivePrefix={arXiv}
}
```

## Support

For issues or questions:
- Check TROUBLESHOOTING section above
- Review HuggingFace model cards
- Check Diffusers documentation: https://huggingface.co/docs/diffusers
- Verify CUDA and PyTorch compatibility

## Next Steps

After text-to-image generation, you might want to:
1. **Image-to-Image**: Modify existing images with prompts
2. **Inpainting**: Fill or edit parts of images
3. **Image Upscaling**: Increase resolution of generated images
4. **Video Generation**: Animate your images (text-to-video)
5. **ControlNet**: Add spatial control to generation

---

**Ready to generate stunning images?** Start with the Quick Start section above! 🎨
