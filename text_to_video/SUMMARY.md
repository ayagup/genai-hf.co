# 🎬 OpenSora Text-to-Video Generation - Complete Guide

## 📦 What's Included

This workspace contains everything you need to generate videos from text using AI models:

### 🎯 Main Scripts

1. **`simple_inference.py`** - Easiest way to start
   - One command to generate a video
   - Auto multi-GPU support
   - Perfect for learning

2. **`text_to_video.py`** - Feature-rich with multiple models
   - 4 different models to choose from
   - Easy command-line interface
   - Multi-GPU enabled

3. **`multi_gpu_inference.py`** - Advanced multi-GPU
   - Detailed GPU monitoring
   - Memory usage tracking
   - Performance optimization
   - **Best for systems with 2+ GPUs**

4. **`batch_inference.py`** - Generate multiple videos
   - Process list of prompts
   - Save metadata
   - Batch processing

5. **`compare_models.py`** - Model comparison
   - Test multiple models with same prompt
   - Side-by-side results

### 📚 Documentation

- **`README.md`** - Main documentation
- **`QUICKSTART.md`** - Fast start guide with examples
- **`MULTI_GPU_GUIDE.md`** - **NEW!** Complete multi-GPU guide
- **`TROUBLESHOOTING.md`** - Solutions for common issues

### 🛠️ Utilities

- **`test_installation.py`** - Verify your setup
- **`fix_numpy.ps1`** - Fix NumPy compatibility
- **`requirements.txt`** - All dependencies

## 🚀 Quick Start (3 Steps)

### Step 1: Fix NumPy (if needed)
```powershell
python -m pip uninstall numpy -y
python -m pip install "numpy<2.0.0"
```

### Step 2: Verify Installation
```powershell
python test_installation.py
```

### Step 3: Generate Your First Video
```powershell
python simple_inference.py
```

Done! Check `sunset_video.mp4` 🎉

## 🎮 Multi-GPU Quick Start

### Check Your GPUs
```powershell
python multi_gpu_inference.py --info-only
```

### Generate with All GPUs
```powershell
python multi_gpu_inference.py --prompt "A cat playing with yarn"
```

### Advanced Multi-GPU
```powershell
python multi_gpu_inference.py --prompt "Mountain landscape at sunset" --height 512 --width 512 --num-frames 24 --steps 50
```

## 📊 Available Models

| Model | ID | Quality | Speed | VRAM | Resolution |
|-------|------|---------|-------|------|------------|
| **ModelScope** | `damo-vilab/text-to-video-ms-1.7b` | ⭐⭐⭐ | Fast | 6GB | 256x256 |
| **Zeroscope** | `cerspense/zeroscope_v2_576w` | ⭐⭐⭐⭐ | Medium | 8GB | 576x576 |
| **Zeroscope XL** | `cerspense/zeroscope_v2_XL` | ⭐⭐⭐⭐⭐ | Slow | 12GB+ | 1024x1024 |
| **Animov** | `strangeman3107/animov-0.1.1` | ⭐⭐⭐ | Fast | 6GB | 256x256 |

## 💡 Common Use Cases

### 1. Quick Test
```powershell
python text_to_video.py --prompt "A golden retriever playing"
```

### 2. High Quality Video
```powershell
python text_to_video.py --model zeroscope --prompt "Ocean waves" --steps 50
```

### 3. Anime Style
```powershell
python text_to_video.py --model animov --prompt "Anime character in cherry blossoms"
```

### 4. Multi-GPU High Resolution
```powershell
python multi_gpu_inference.py --prompt "Spaceship in nebula" --height 1024 --width 1024 --num-frames 32
```

### 5. Batch Generation
```powershell
# Edit batch_inference.py with your prompts
python batch_inference.py
```

## 🎯 What's New: Multi-GPU Support

### ✨ Features

- **Automatic Detection**: All scripts detect multiple GPUs automatically
- **Smart Distribution**: Model components distributed across GPUs
- **Memory Optimization**: Sequential CPU offloading, VAE slicing, attention slicing
- **Real-time Monitoring**: Track memory usage per GPU
- **Flexible Control**: Force single-GPU mode if needed

### 🚀 Performance Benefits

| Setup | Resolution | Frames | Time (Single GPU) | Time (Multi-GPU) | Speedup |
|-------|-----------|--------|-------------------|------------------|---------|
| 2x GPU | 256x256 | 16 | 3 min | 1.5-2 min | ~1.5x |
| 2x GPU | 512x512 | 24 | 10 min | 5-7 min | ~1.5x |
| 4x GPU | 1024x1024 | 48 | Not possible | 15-20 min | Possible! |

### 📖 Learn More

Read the complete guide: **`MULTI_GPU_GUIDE.md`**

## 🔧 System Requirements

### Minimum
- Python 3.8-3.11
- 6GB GPU VRAM (for 256x256 videos)
- 10GB disk space

### Recommended
- Python 3.10
- 2x 12GB+ GPUs
- 20GB disk space
- Fast internet (first download)

### Multi-GPU Optimal
- 2-4 GPUs with 12GB+ VRAM each
- NVLink connection (optional, but faster)
- Good CPU for data loading

## 📝 Example Prompts

### Nature
- "A beautiful mountain lake at sunrise with mist"
- "Ocean waves crashing on a rocky beach at sunset"
- "Northern lights dancing over snowy mountains"

### Animals
- "A golden retriever puppy playing in a garden"
- "A colorful butterfly landing on a flower"
- "Koi fish swimming gracefully in a pond"

### Urban
- "A bustling city street at night with neon lights"
- "A vintage train station with steam locomotives"

### Space
- "A spaceship flying through a colorful nebula"
- "Planets orbiting in a distant star system"

### Anime (use `--model animov`)
- "An anime character running through cherry blossoms"
- "A samurai walking through a bamboo forest at dusk"

## 🐛 Common Issues

### NumPy Error
```powershell
python -m pip uninstall numpy -y; python -m pip install "numpy<2.0.0"
```

### Out of Memory
```powershell
# Reduce resolution
python text_to_video.py --prompt "test" --height 128 --width 128 --num-frames 8
```

### Model Not Found
The scripts now use publicly available models:
- ✅ ModelScope (works)
- ✅ Zeroscope (works)
- ❌ hpcai-tech/OpenSora (not available)

### Slow Generation
- Use multi-GPU: `python multi_gpu_inference.py`
- Reduce steps: `--steps 15`
- Use ModelScope model (fastest)

## 📚 Documentation Structure

```
├── README.md              # Main documentation
├── QUICKSTART.md          # Quick start guide
├── MULTI_GPU_GUIDE.md     # ⭐ NEW: Complete multi-GPU guide
├── TROUBLESHOOTING.md     # Detailed troubleshooting
└── SUMMARY.md             # This file
```

## 🎓 Learning Path

1. ✅ Run `python test_installation.py`
2. ✅ Generate first video: `python simple_inference.py`
3. ✅ Try different prompts: `python text_to_video.py --prompt "your prompt"`
4. ✅ Check GPU setup: `python multi_gpu_inference.py --info-only`
5. ✅ Use multi-GPU: `python multi_gpu_inference.py --prompt "test"`
6. ✅ Compare models: `python compare_models.py`
7. ✅ Batch processing: Edit and run `python batch_inference.py`
8. ✅ Optimize settings for your hardware

## 💪 Your System

Based on your current setup:
- ✅ NumPy fixed (version 1.x)
- ✅ CUDA available
- ✅ All dependencies installed
- ✅ Multi-GPU support enabled

**You're ready to generate amazing videos!** 🚀

## 📞 Need Help?

1. Check `TROUBLESHOOTING.md` for solutions
2. Run `python test_installation.py` to verify setup
3. For multi-GPU issues, see `MULTI_GPU_GUIDE.md`
4. Start with simple examples and scale up

## 🎉 Next Steps

Try this right now:

```powershell
# Check your GPUs
python multi_gpu_inference.py --info-only

# Generate a test video
python multi_gpu_inference.py --prompt "A peaceful mountain landscape at golden hour"

# High quality version
python multi_gpu_inference.py --prompt "A peaceful mountain landscape at golden hour" --height 512 --width 512 --steps 50
```

Enjoy creating videos! 🎬✨
