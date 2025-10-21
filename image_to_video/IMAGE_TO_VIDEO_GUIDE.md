# 🎬 Image-to-Video Generation Guide

Complete guide for converting images to videos using AI with multi-GPU support.

## 📋 Overview

This pipeline allows you to:
- ✅ Convert static images into animated videos
- ✅ Guide generation with text prompts (model-dependent)
- ✅ Control motion strength and style
- ✅ Use multiple GPUs automatically
- ✅ Batch process multiple images
- ✅ Load images from local files or URLs

## 🎯 Available Models

### 1. Stable Video Diffusion (SVD)
**Model ID:** `stabilityai/stable-video-diffusion-img2vid`

- ✅ High quality video generation
- ✅ No text prompt needed (motion-based)
- ✅ 25 frames @ 576x576
- ✅ Best for: Natural animations, camera movements
- 💾 Memory: ~6-8GB VRAM

### 2. Stable Video Diffusion XT
**Model ID:** `stabilityai/stable-video-diffusion-img2vid-xt`

- ✅ Extended frame support (up to 25 frames)
- ✅ Higher quality than base SVD
- ✅ Better temporal consistency
- 💾 Memory: ~8-10GB VRAM

### 3. I2VGen-XL
**Model ID:** `ali-vilab/i2vgen-xl`

- ✅ **Text-guided** generation
- ✅ Control animation with prompts
- ✅ 16 frames @ 512x512
- ✅ Best for: Specific actions, directed motion
- 💾 Memory: ~10-12GB VRAM

## 🚀 Quick Start

### Basic Usage (SVD)

```powershell
python image_to_video_multi_gpu.py --image photo.jpg --output video.mp4
```

### Text-Guided Generation (I2VGen-XL)

```powershell
python image_to_video_multi_gpu.py --image photo.jpg --model i2vgen-xl --prompt "A person walking forward slowly"
```

### High Motion

```powershell
python image_to_video_multi_gpu.py --image photo.jpg --motion 200 --frames 25
```

### From URL

```powershell
python image_to_video_multi_gpu.py --image "https://example.com/image.jpg" --output result.mp4
```

## 📊 Command-Line Arguments

### Required
- `--image PATH` - Path to input image (local file or URL)

### Optional
- `--prompt TEXT` - Text prompt (for text-guided models)
- `--model NAME` - Model to use: `svd`, `svd-xt`, `i2vgen-xl` (default: `svd`)
- `--output PATH` - Output video path (default: `output_video.mp4`)
- `--num-frames N` - Number of frames (default: model recommended)
- `--steps N` - Inference steps (default: 25)
- `--fps N` - Frames per second (default: 7)
- `--motion N` - Motion strength 0-255 (SVD only, default: 127)
- `--noise FLOAT` - Noise augmentation (SVD only, default: 0.02)
- `--decode-chunk-size N` - VAE chunk size (default: 8, lower = less memory)
- `--no-multi-gpu` - Force single GPU mode
- `--list-models` - List available models
- `--info-only` - Show GPU information

## 💡 Examples

### 1. Portrait Animation
```powershell
python image_to_video_multi_gpu.py --image portrait.jpg --motion 100 --frames 25 --fps 10
```

### 2. Landscape with Camera Movement
```powershell
python image_to_video_multi_gpu.py --image landscape.jpg --motion 150 --steps 30
```

### 3. Text-Guided Action
```powershell
python image_to_video_multi_gpu.py --image person.jpg --model i2vgen-xl --prompt "The person waves their hand and smiles"
```

### 4. Batch Processing
```powershell
python batch_image_to_video.py --images img1.jpg img2.jpg img3.jpg --output-dir my_videos
```

### 5. With Text Prompts (Batch)
```powershell
python batch_image_to_video.py --images img1.jpg img2.jpg --prompts "dancing" "jumping" --text-guided --model ali-vilab/i2vgen-xl
```

## 🎮 Multi-GPU Usage

### Automatic Multi-GPU

All scripts detect and use multiple GPUs automatically:

```powershell
# Automatically uses all GPUs
python image_to_video_multi_gpu.py --image photo.jpg
```

### Check GPU Setup

```powershell
python image_to_video_multi_gpu.py --info-only
```

### Force Single GPU

```powershell
python image_to_video_multi_gpu.py --image photo.jpg --no-multi-gpu
```

### Memory Optimization

For systems with limited VRAM:

```powershell
python image_to_video_multi_gpu.py --image photo.jpg --decode-chunk-size 4 --num-frames 14
```

## 🎨 Motion Control (SVD Models)

### Motion Strength (`--motion`)

Controls how much the image moves/changes:

| Value | Effect | Best For |
|-------|--------|----------|
| 50-100 | Subtle motion | Portraits, close-ups |
| 100-150 | Moderate motion | General scenes |
| 150-200 | Strong motion | Action, dynamic scenes |
| 200-255 | Maximum motion | Dramatic effects |

### Noise Augmentation (`--noise`)

Controls variation in the animation:

| Value | Effect |
|-------|--------|
| 0.0 | Minimal variation (more faithful to image) |
| 0.02 | Default balance |
| 0.05 | More creative variation |
| 0.1+ | High variation (may diverge from image) |

## 📝 Text Prompts for I2VGen-XL

### Good Prompts

✅ **Specific Actions**
- "A person walking forward slowly"
- "Clouds moving across the sky"
- "Waves crashing on the beach"

✅ **Camera Movements**
- "Camera panning right to left"
- "Zoom in on the face"
- "Camera moving forward"

✅ **Natural Motion**
- "Wind blowing through hair"
- "Trees swaying gently"
- "Water flowing downstream"

### Less Effective Prompts

❌ Too vague: "something happens"
❌ Too complex: "person does multiple actions sequentially"
❌ Contradictory: "standing still while running"

### Tips for Better Prompts

1. **Be specific** about the motion
2. **Use simple language** (one action)
3. **Describe speed**: "slowly", "quickly", "gently"
4. **Include direction** if relevant
5. **Keep it under 20 words**

## 🔧 Performance Optimization

### For Single GPU (8GB)

```powershell
python image_to_video_multi_gpu.py --image photo.jpg --decode-chunk-size 4 --num-frames 14 --steps 20
```

### For Dual GPU (2x 12GB)

```powershell
python image_to_video_multi_gpu.py --image photo.jpg --model svd-xt --num-frames 25 --steps 30
```

### For Quad GPU (4x 12GB+)

```powershell
# Can process multiple images simultaneously
python batch_image_to_video.py --images *.jpg --output-dir batch_output
```

## 📊 Generation Times

| Setup | Resolution | Frames | Time |
|-------|-----------|--------|------|
| Single 8GB GPU | 576x576 | 14 | 3-4 min |
| Single 8GB GPU | 576x576 | 25 | 5-7 min |
| Dual 12GB GPU | 576x576 | 25 | 3-4 min |
| Quad GPU | 576x576 | 25 | 2-3 min |

## 🎯 Best Practices

### 1. Input Image Quality

- ✅ Use high-resolution images (1024x1024 or higher)
- ✅ Good lighting and clear subjects
- ✅ Centered composition works best
- ✅ JPG or PNG formats

### 2. Model Selection

| Use Case | Recommended Model |
|----------|------------------|
| Natural animation | SVD or SVD-XT |
| Specific actions | I2VGen-XL |
| Portrait animation | SVD with motion 80-120 |
| Landscape panning | SVD with motion 150-180 |
| Object interaction | I2VGen-XL with descriptive prompt |

### 3. Parameter Tuning

Start with defaults, then adjust:

```powershell
# Step 1: Test with defaults
python image_to_video_multi_gpu.py --image test.jpg

# Step 2: Adjust motion if needed
python image_to_video_multi_gpu.py --image test.jpg --motion 150

# Step 3: Increase quality
python image_to_video_multi_gpu.py --image test.jpg --motion 150 --steps 40 --frames 25
```

### 4. Batch Processing

For multiple images:

```powershell
# Create a list of images
python batch_image_to_video.py --images folder/*.jpg --output-dir results
```

## 🐛 Troubleshooting

### Issue: Out of Memory

**Solutions:**
```powershell
# Reduce chunk size
--decode-chunk-size 4

# Reduce frames
--num-frames 14

# Reduce steps
--steps 20

# Use smaller image
```

### Issue: Poor Animation Quality

**Solutions:**
```powershell
# Increase inference steps
--steps 40

# Adjust motion (SVD)
--motion 150

# Try different model
--model svd-xt

# Improve input image quality
```

### Issue: Animation Too Fast/Slow

**Solutions:**
```powershell
# Adjust FPS
--fps 10  # Slower
--fps 5   # Even slower

# Adjust motion strength (SVD)
--motion 80   # Subtle
--motion 180  # Dramatic
```

### Issue: Model Download Fails

**Check internet connection and try:**
```powershell
# Use Hugging Face CLI to pre-download
huggingface-cli login
huggingface-cli download stabilityai/stable-video-diffusion-img2vid
```

## 📚 Code Example

### Python Script Usage

```python
from image_to_video_multi_gpu import generate_video_from_image_multi_gpu

# Basic usage
frames = generate_video_from_image_multi_gpu(
    image_path="photo.jpg",
    output_path="video.mp4",
    model_name="svd",
    num_frames=25,
    motion_bucket_id=127,
)

# Text-guided
frames = generate_video_from_image_multi_gpu(
    image_path="photo.jpg",
    prompt="A person walking forward",
    model_name="i2vgen-xl",
    output_path="video.mp4",
)
```

## 🎓 Advanced Topics

### Custom Pipeline Configuration

```python
import torch
from diffusers import StableVideoDiffusionPipeline

pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid",
    torch_dtype=torch.float16,
)

# Multi-GPU optimization
if torch.cuda.device_count() > 1:
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()

# Generate
frames = pipe(
    image=image,
    num_frames=25,
    decode_chunk_size=8,
    motion_bucket_id=127,
).frames[0]
```

### Parallel Batch Processing

For processing many images efficiently across multiple GPUs:

```python
from concurrent.futures import ProcessPoolExecutor

def process_image(image_path):
    return generate_video_from_image_multi_gpu(
        image_path=image_path,
        model_name="svd"
    )

with ProcessPoolExecutor(max_workers=4) as executor:
    results = executor.map(process_image, image_list)
```

## 📊 Comparison: SVD vs I2VGen-XL

| Feature | SVD | I2VGen-XL |
|---------|-----|-----------|
| Text Prompts | ❌ No | ✅ Yes |
| Motion Control | ✅ Yes (motion_bucket_id) | ⚠️ Limited |
| Quality | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| Speed | Fast | Medium |
| VRAM | 6-8GB | 10-12GB |
| Best For | Natural animations | Directed actions |

## 🎬 Sample Workflows

### Workflow 1: Social Media Content

```powershell
# 1. Generate short, engaging videos
python image_to_video_multi_gpu.py --image product.jpg --motion 150 --fps 15 --frames 15

# Result: 1-second eye-catching video
```

### Workflow 2: Presentation Animation

```powershell
# 1. Convert slide images to videos
python batch_image_to_video.py --images slide*.jpg --fps 5 --motion 80

# Result: Smooth slide transitions
```

### Workflow 3: Character Animation

```powershell
# 1. Use text guidance for specific actions
python image_to_video_multi_gpu.py --image character.jpg --model i2vgen-xl --prompt "character waving and smiling" --fps 12

# Result: Directed character animation
```

## 💪 Summary

- ✅ Three powerful models available (SVD, SVD-XT, I2VGen-XL)
- ✅ Automatic multi-GPU support
- ✅ Text-guided or motion-controlled generation
- ✅ Batch processing capabilities
- ✅ Flexible parameter control
- ✅ Memory optimization options

**Start animating your images today!** 🚀
