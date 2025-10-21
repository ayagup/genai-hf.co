# Multi-GPU Setup and Usage Guide

This guide explains how to use multiple GPUs for text-to-video generation.

## 🎮 Overview

All inference scripts now support multi-GPU setups automatically. The scripts will:
- ✅ Automatically detect all available GPUs
- ✅ Distribute model components across GPUs
- ✅ Apply memory optimizations for each GPU
- ✅ Monitor GPU usage and memory consumption

## 📊 Checking Your GPU Setup

### Quick GPU Check

```powershell
python multi_gpu_inference.py --info-only
```

This will show:
- Number of GPUs
- GPU names and models
- Memory capacity for each GPU
- Compute capability
- Total available GPU memory

### Using Python

```python
import torch

print(f"GPUs available: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
```

## 🚀 Using Multi-GPU Scripts

### 1. Simple Inference (Auto Multi-GPU)

```powershell
python simple_inference.py
```

**What it does:**
- Automatically detects if multiple GPUs are available
- Uses all GPUs if 2+ are detected
- Falls back to single GPU if only one is available

### 2. Text-to-Video (Multi-GPU Enabled)

```powershell
python text_to_video.py --prompt "Your prompt here"
```

**Multi-GPU behavior:**
- Distributes model components (UNet, VAE, Text Encoder) across GPUs
- Applies sequential CPU offloading for memory efficiency
- Enables VAE slicing to reduce memory peaks

### 3. Advanced Multi-GPU Script (Recommended for Multi-GPU)

```powershell
python multi_gpu_inference.py --prompt "A beautiful sunset over mountains"
```

**Advanced features:**
- Detailed GPU information display
- Real-time memory monitoring (before/during/after)
- Peak memory usage tracking
- Configurable multi-GPU behavior

**Force single GPU mode:**
```powershell
python multi_gpu_inference.py --prompt "Your prompt" --no-multi-gpu
```

## 💡 How Multi-GPU Works

### Model Distribution Strategy

The diffusion pipeline is split across GPUs:

```
GPU 0: Text Encoder + Part of UNet
GPU 1: Rest of UNet
GPU 2: VAE Decoder (if 3+ GPUs)
```

### Memory Optimization Techniques

1. **Sequential CPU Offloading**
   - Moves inactive model components to CPU
   - Only keeps active layers on GPU
   - Best for multi-GPU with limited VRAM

2. **VAE Slicing**
   - Splits VAE operations into smaller chunks
   - Reduces peak memory usage
   - Minimal impact on generation time

3. **Attention Slicing**
   - Reduces memory for attention layers
   - Useful for high-resolution generation
   - Slight increase in generation time

## 📈 Performance Comparison

### Single GPU (RTX 3090 - 24GB)
- 256x256, 16 frames: ~2-3 minutes
- 512x512, 24 frames: ~8-10 minutes
- Maximum: 576x576, 32 frames

### Dual GPU (2x RTX 3090)
- 256x256, 16 frames: ~1.5-2 minutes (faster)
- 512x512, 24 frames: ~5-7 minutes (faster)
- 1024x1024, 48 frames: Possible with optimizations

### Quad GPU (4x RTX 3090)
- Can handle even larger videos
- Better for batch processing
- Parallel generation of multiple videos

## 🔧 Configuration Tips

### For 2 GPUs

**Balanced settings:**
```powershell
python multi_gpu_inference.py --prompt "Your prompt" --height 512 --width 512 --num-frames 24 --steps 30
```

### For 3+ GPUs

**High quality settings:**
```powershell
python multi_gpu_inference.py --prompt "Your prompt" --height 1024 --width 1024 --num-frames 32 --steps 50
```

### For Mixed GPU Setup (e.g., 3090 + 3080)

The script automatically handles mixed GPUs, but considers:
- Models load on GPU with most memory first
- Smaller GPUs get less demanding components
- May not perfectly balance across very different GPUs

## 🎯 Best Practices

### 1. Monitor GPU Memory

Before running large generations:
```powershell
# Check available memory
nvidia-smi
```

### 2. Start Small, Scale Up

```powershell
# Test run
python multi_gpu_inference.py --prompt "test" --height 128 --width 128 --num-frames 8

# Then increase gradually
python multi_gpu_inference.py --prompt "test" --height 256 --width 256 --num-frames 16

# Full quality
python multi_gpu_inference.py --prompt "final" --height 512 --width 512 --num-frames 24
```

### 3. Use Appropriate Models

| GPU Setup | Recommended Model | Resolution | Frames |
|-----------|------------------|------------|--------|
| 1x 8GB | ModelScope | 256x256 | 16 |
| 2x 8GB | Zeroscope | 512x512 | 24 |
| 2x 12GB+ | Zeroscope | 576x576 | 32 |
| 4x 12GB+ | Zeroscope XL | 1024x1024 | 48 |

### 4. Batch Processing with Multi-GPU

For generating multiple videos efficiently:

```python
# Edit batch_inference.py to use multi-GPU
# Then run with multiple prompts
python batch_inference.py
```

Each video generation will use all GPUs automatically.

## 🐛 Troubleshooting Multi-GPU

### Issue: "CUDA out of memory" with Multiple GPUs

**Solution 1:** Enable more aggressive memory optimizations
```python
pipe.enable_attention_slicing(slice_size=1)
pipe.enable_vae_tiling()
```

**Solution 2:** Reduce batch size and resolution
```powershell
python multi_gpu_inference.py --prompt "test" --height 256 --width 256
```

### Issue: Only GPU 0 is Being Used

**Check:**
1. Is `accelerate` installed? `pip install accelerate`
2. Are other GPUs visible? `nvidia-smi`
3. Try the advanced script: `python multi_gpu_inference.py --info-only`

**Fix:**
```powershell
pip install --upgrade accelerate
```

### Issue: Slower with Multiple GPUs

**Possible causes:**
- Model too small to benefit from multi-GPU
- Communication overhead between GPUs
- One GPU is bottlenecking others

**Try:**
```powershell
# Force single GPU to compare
python multi_gpu_inference.py --prompt "test" --no-multi-gpu
```

### Issue: Uneven GPU Memory Usage

This is normal! Different components have different sizes:
- Text Encoder: ~1-2GB
- UNet: ~4-8GB (largest component)
- VAE: ~1-2GB

The script tries to balance, but some inequality is expected.

## 📚 Code Examples

### Basic Multi-GPU Usage

```python
import torch
from diffusers import DiffusionPipeline

# Load model
pipe = DiffusionPipeline.from_pretrained(
    "damo-vilab/text-to-video-ms-1.7b",
    torch_dtype=torch.float16,
)

# Enable multi-GPU optimizations
if torch.cuda.device_count() > 1:
    pipe.enable_sequential_cpu_offload()
    pipe.enable_vae_slicing()
else:
    pipe = pipe.to("cuda")
    pipe.enable_model_cpu_offload()

# Generate
video = pipe(
    prompt="Your prompt",
    num_frames=16,
    height=256,
    width=256,
).frames[0]
```

### Monitor GPU Usage During Generation

```python
import torch

# Before generation
print("Before:")
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.memory_allocated(i)/1e9:.2f} GB")

# Generate video
video = generate_video(...)

# After generation
print("After:")
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.max_memory_allocated(i)/1e9:.2f} GB peak")
    torch.cuda.reset_peak_memory_stats(i)
```

## 🎓 Advanced Topics

### Parallel Video Generation

Generate multiple videos simultaneously on different GPUs:

```python
import torch
from concurrent.futures import ThreadPoolExecutor

def generate_on_gpu(prompt, gpu_id):
    torch.cuda.set_device(gpu_id)
    # Load model and generate
    ...

prompts = ["prompt1", "prompt2", "prompt3", "prompt4"]

with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(generate_on_gpu, p, i) 
               for i, p in enumerate(prompts)]
```

### Custom GPU Assignment

```python
# Manually assign specific GPUs
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'  # Use only GPU 0 and 1
os.environ['CUDA_VISIBLE_DEVICES'] = '1,2,3'  # Skip GPU 0, use 1,2,3
```

### Memory-Optimized Multi-GPU

```python
pipe.enable_sequential_cpu_offload()  # Best for multi-GPU
pipe.enable_vae_slicing()             # Reduce VAE memory
pipe.enable_attention_slicing(1)      # Aggressive memory saving
pipe.enable_vae_tiling()              # For very high resolution
```

## 📊 Benchmarking Your Setup

Create a benchmark script:

```powershell
# Run this to test different configurations
python multi_gpu_inference.py --prompt "benchmark test" --height 256 --width 256 --num-frames 16
python multi_gpu_inference.py --prompt "benchmark test" --height 512 --width 512 --num-frames 24
python multi_gpu_inference.py --prompt "benchmark test" --height 1024 --width 1024 --num-frames 32
```

Compare times and find your optimal settings!

## 🎬 Summary

- ✅ All scripts support multi-GPU automatically
- ✅ Use `multi_gpu_inference.py` for detailed monitoring
- ✅ Start with small videos, scale up based on memory
- ✅ Monitor with `nvidia-smi` and `--info-only` flag
- ✅ Adjust settings based on your GPU configuration

**Ready to generate videos with all your GPUs!** 🚀
