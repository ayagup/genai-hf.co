# OpenSora Inference with Hugging Face Models

This repository contains sample inference programs for OpenSora text-to-video generation using Hugging Face models.

## Files

- **`opensora_inference.py`**: Full-featured inference script with command-line arguments
- **`simple_inference.py`**: Simplified version for quick testing (with multi-GPU support)
- **`text_to_video.py`**: Easy-to-use script with multiple model options (multi-GPU enabled)
- **`multi_gpu_inference.py`**: **NEW!** Advanced multi-GPU optimized script with detailed monitoring
- **`batch_inference.py`**: Batch processing for multiple prompts
- **`compare_models.py`**: Compare different models side-by-side
- **`requirements.txt`**: Required Python packages
- **`test_installation.py`**: Verify installation and dependencies
- **`TROUBLESHOOTING.md`**: Detailed troubleshooting guide
- **`QUICKSTART.md`**: Quick start guide with examples
- **`fix_numpy.ps1`**: Automated fix script for NumPy issues

## ⚠️ Important: NumPy Compatibility

**If you see errors about NumPy version incompatibility**, run this **FIRST**:

```powershell
python -m pip uninstall numpy -y
python -m pip install "numpy<2.0.0"
```

## Installation

### Quick Setup (Recommended)

1. **Fix NumPy version (CRITICAL):**
```powershell
python -m pip uninstall numpy -y
python -m pip install "numpy<2.0.0"
```

2. **Install dependencies:**
```powershell
pip install -r requirements.txt
```

3. **Verify installation:**
```powershell
python test_installation.py
```

### Alternative: Fresh Environment

1. Create a virtual environment (recommended):
```powershell
python -m venv venv
.\venv\Scripts\activate
```

2. Install NumPy 1.x first:
```powershell
pip install "numpy<2.0.0"
pip install -r requirements.txt
```

3. Test installation:
```powershell
python test_installation.py
```

## Usage

### Quick Start - Simple Example

The easiest way to generate a video:

```powershell
python simple_inference.py
```

This will generate a video with a default prompt using the ModelScope text-to-video model.

### Using Different Models

Use the new `text_to_video.py` script with multiple model options:

**List available models:**
```powershell
python text_to_video.py --list-models
```

**Generate with ModelScope (default, fastest):**
```powershell
python text_to_video.py --prompt "A cat playing with a ball of yarn"
```

**Generate with Zeroscope (higher quality):**
```powershell
python text_to_video.py --model zeroscope --prompt "A spaceship flying through space"
```

**Compare multiple models:**
```powershell
python compare_models.py
```

### Available Models

1. **ModelScope** (`damo-vilab/text-to-video-ms-1.7b`) - Recommended for beginners
   - Good quality, fast generation
   - 256x256 resolution, 16 frames
   - Lower VRAM requirements (~6GB)

2. **Zeroscope v2 576w** (`cerspense/zeroscope_v2_576w`)
   - Higher resolution videos
   - 576x576 resolution, 24 frames
   - Requires ~8GB VRAM

3. **Zeroscope v2 XL** (`cerspense/zeroscope_v2_XL`)
   - Highest quality
   - 1024x1024 resolution
   - Requires ~12GB+ VRAM

4. **Animov** (`strangeman3107/animov-0.1.1`)
   - Anime style videos
   - 256x256 resolution, 16 frames

### Simple Usage

Edit the prompt in `simple_inference.py` and run:
```bash
python simple_inference.py
```

### Advanced Usage

Use the full-featured script with custom parameters:

```bash
python opensora_inference.py --prompt "A cat playing with a ball of yarn" --output cat_video.mp4
```

### Command-Line Arguments (Advanced)

For `text_to_video.py`:

- `--prompt`: Text prompt for video generation (required)
- `--model`: Model to use: `modelscope`, `zeroscope`, `zeroscope-xl`, `animov`
- `--list-models`: List all available models
- `--output`: Output video file path (default: `output.mp4`)
- `--num-frames`: Number of frames (default: model recommended)
- `--height`: Video height (default: model recommended)
- `--width`: Video width (default: model recommended)
- `--steps`: Number of inference steps (default: 25)
- `--guidance`: Guidance scale (default: 9.0)

For the original `opensora_inference.py`:

- `--prompt`: Text prompt for video generation (required)
- `--model`: Hugging Face model identifier (default: `damo-vilab/text-to-video-ms-1.7b`)
- `--num-frames`: Number of frames to generate (default: 16)
- `--height`: Video height in pixels (default: 256)
- `--width`: Video width in pixels (default: 256)
- `--num-inference-steps`: Number of denoising steps (default: 50)
- `--guidance-scale`: Guidance scale for classifier-free guidance (default: 7.5)
- `--output`: Output video file path (default: `output.mp4`)
- `--seed`: Random seed for reproducibility (optional)
- `--device`: Device to run inference on: `cuda`, `cpu`, or `mps` (default: `cuda`)

### Examples

1. Basic generation with ModelScope:
```powershell
python text_to_video.py --prompt "A golden retriever playing in a park"
```

2. High-quality with Zeroscope:
```powershell
python text_to_video.py --model zeroscope --prompt "Ocean waves at sunset" --steps 50
```

3. Anime style with Animov:
```powershell
python text_to_video.py --model animov --prompt "An anime character running through cherry blossoms"
```

4. Custom resolution and frames:
```powershell
python text_to_video.py --prompt "A butterfly landing on a flower" --height 512 --width 512 --num-frames 24
```

5. Using the advanced script:
```powershell
python opensora_inference.py --prompt "A spaceship flying through a nebula" --model damo-vilab/text-to-video-ms-1.7b
```

6. Compare multiple models side-by-side:
```powershell
python compare_models.py
```

7. **Multi-GPU generation (NEW!):**
```powershell
python multi_gpu_inference.py --prompt "A beautiful landscape" --steps 50
```

8. Check GPU information:
```powershell
python multi_gpu_inference.py --info-only
```

## Notes

- **Multi-GPU Support**: All scripts now automatically detect and use multiple GPUs if available:
  - `simple_inference.py` - Auto-detects multiple GPUs
  - `text_to_video.py` - Multi-GPU enabled by default
  - `multi_gpu_inference.py` - Advanced multi-GPU with detailed monitoring
  - Models are distributed across GPUs automatically using `accelerate` library
  - Memory optimizations are applied automatically
  
- **GPU Memory**: Video generation is memory-intensive. If you encounter OOM errors, try:
  - Reducing `--num-frames`
  - Reducing `--height` and `--width`
  - Using CPU offloading (enabled by default on CUDA)
  
- **Model Availability**: The models used are publicly available on Hugging Face:
  - ✅ **ModelScope** (`damo-vilab/text-to-video-ms-1.7b`) - Works out of the box
  - ✅ **Zeroscope** (`cerspense/zeroscope_v2_576w`) - Works out of the box
  - ✅ **Zeroscope XL** (`cerspense/zeroscope_v2_XL`) - Works out of the box
  - ✅ **Animov** (`strangeman3107/animov-0.1.1`) - Works out of the box
  - ❌ **OpenSora** (`hpcai-tech/OpenSora`) - Not publicly available
  
  No authentication required for the working models!

- **Alternative Models**: If you want to try other models:
  - `ali-vilab/text-to-video-synthesis`
  - Check Hugging Face for more: https://huggingface.co/models?pipeline_tag=text-to-video

## Troubleshooting

1. **CUDA Out of Memory**: Reduce resolution or number of frames
2. **Model not found**: Try alternative model names or login to Hugging Face
3. **Slow generation**: This is normal for video generation, especially on CPU

## Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended, 8GB+ VRAM)
- ~10GB disk space for model weights

## License

This code is provided as-is for educational and research purposes.
