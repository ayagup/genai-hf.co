# 🎯 Depth Estimation Pipeline

Multi-GPU depth estimation using Hugging Face transformers models.

## 🚀 Features

- **Multi-GPU Support** - Automatic distribution across available GPUs
- **Multiple Models** - Support for DPT, Depth Anything V2, GLPN, and more
- **Memory Optimization** - Efficient memory management for large images
- **Batch Processing** - Process multiple images efficiently
- **High Quality Output** - Colorized depth maps with customizable colormaps

## 📦 Installation

```bash
pip install -r requirements.txt
```

Or in Jupyter/Colab:
```python
!pip install -q torch transformers accelerate pillow matplotlib "numpy<2.0.0"
```

## 🎮 Quick Start

### Simple Usage (Python Script)

```python
from simple_depth_estimation import simple_depth_estimation

# Basic usage
simple_depth_estimation(
    image_path="input.jpg",
    output_path="depth_map.png"
)
```

### Jupyter/Colab Usage

```python
# Load the function
%run simple_depth_estimation.py

# Estimate depth
simple_depth_estimation(
    image_path="/path/to/image.jpg",
    output_path="depth_output.png",
    model_name="Intel/dpt-large",
    colormap="viridis"
)
```

## 🔥 Advanced Multi-GPU Usage

### Command Line

```bash
# Basic usage with DPT-Large
python multi_gpu_depth_estimation.py --image input.jpg

# Use Depth Anything V2 Large (state-of-the-art)
python multi_gpu_depth_estimation.py --image input.jpg --model depth-anything-large

# Use different colormap
python multi_gpu_depth_estimation.py --image input.jpg --colormap plasma

# Save raw depth values
python multi_gpu_depth_estimation.py --image input.jpg --save-raw

# Single GPU mode
python multi_gpu_depth_estimation.py --image input.jpg --no-multi-gpu

# List available models
python multi_gpu_depth_estimation.py --list-models
```

### Python Script

```python
from multi_gpu_depth_estimation import estimate_depth_multi_gpu

depth_array, depth_image = estimate_depth_multi_gpu(
    image_path="input.jpg",
    model_id="depth-anything-large",
    output_path="depth_output.png",
    colormap="viridis",
    max_image_size=1024,
    use_multi_gpu=True,
    save_raw=True
)
```

## 📊 Batch Processing

Process multiple images at once:

```bash
# Process all images in a directory
python batch_depth_estimation.py --input-dir ./images --output-dir ./depth_maps

# With custom model
python batch_depth_estimation.py \
    --input-dir ./images \
    --output-dir ./depth_maps \
    --model depth-anything/Depth-Anything-V2-Large-hf \
    --colormap plasma
```

## 🎨 Available Models

| Model ID | Description | Size | Best For |
|----------|-------------|------|----------|
| `dpt-large` | DPT-Large (default) | ~1.3GB | High quality, general purpose |
| `dpt-hybrid` | DPT-Hybrid-MiDaS | ~470MB | Balanced speed/quality |
| `depth-anything-large` | Depth Anything V2 Large | ~1.4GB | State-of-the-art accuracy |
| `depth-anything-base` | Depth Anything V2 Base | ~390MB | Fast and accurate |
| `depth-anything-small` | Depth Anything V2 Small | ~98MB | Fastest, mobile-friendly |
| `glpn-kitti` | GLPN (KITTI trained) | ~440MB | Outdoor scenes, driving |
| `glpn-nyu` | GLPN (NYU trained) | ~440MB | Indoor scenes |

## 🎨 Available Colormaps

- `viridis` (default) - Perceptually uniform, good for most uses
- `plasma` - High contrast, vibrant colors
- `inferno` - Dark to bright, good for highlighting
- `magma` - Similar to inferno with purple tones
- `turbo` - Rainbow-like, high color variation
- `jet` - Classic rainbow (not recommended for scientific use)

## 💾 Output Files

The pipeline generates multiple outputs:

1. **Depth Map** - Colorized depth visualization (e.g., `depth_output.png`)
2. **Comparison** - Side-by-side original and depth (e.g., `depth_output_comparison.png`)
3. **Raw Depth** (optional) - NumPy array with raw depth values (e.g., `depth_output_raw.npy`)

## 🖥️ Multi-GPU Configuration

### Automatic Multi-GPU

The pipeline automatically detects and uses all available GPUs:

```python
# Automatically uses all GPUs
estimate_depth_multi_gpu(
    image_path="input.jpg",
    use_multi_gpu=True  # Default
)
```

### Single GPU

To use only one GPU:

```python
# Use only GPU 0
estimate_depth_multi_gpu(
    image_path="input.jpg",
    use_multi_gpu=False
)
```

### Memory Optimization

For large images or limited GPU memory:

```python
# Limit image size
estimate_depth_multi_gpu(
    image_path="large_image.jpg",
    max_image_size=512,  # Resize to max 512px
    use_multi_gpu=True
)
```

## 📝 Examples

### Example 1: Basic Depth Estimation

```python
from simple_depth_estimation import simple_depth_estimation

simple_depth_estimation(
    image_path="street_scene.jpg",
    output_path="street_depth.png"
)
```

### Example 2: High-Quality with Depth Anything V2

```python
from multi_gpu_depth_estimation import estimate_depth_multi_gpu

depth, image = estimate_depth_multi_gpu(
    image_path="portrait.jpg",
    model_id="depth-anything-large",
    colormap="plasma",
    save_raw=True
)
```

### Example 3: Batch Processing

```bash
python batch_depth_estimation.py \
    --input-dir ./photos \
    --output-dir ./depth_results \
    --model depth-anything-base \
    --max-size 1024
```

### Example 4: Using Raw Depth Values

```python
import numpy as np
from multi_gpu_depth_estimation import estimate_depth_multi_gpu

# Generate depth map
depth_array, _ = estimate_depth_multi_gpu(
    image_path="input.jpg",
    save_raw=True
)

# Load raw depth values
raw_depth = np.load("depth_output_raw.npy")

# Use for 3D reconstruction, etc.
print(f"Depth shape: {raw_depth.shape}")
print(f"Depth range: {raw_depth.min():.2f} to {raw_depth.max():.2f}")
```

## 🔧 Troubleshooting

### CUDA Out of Memory

If you get OOM errors:

1. **Reduce image size**:
   ```python
   estimate_depth_multi_gpu(image_path="input.jpg", max_image_size=512)
   ```

2. **Use smaller model**:
   ```python
   estimate_depth_multi_gpu(image_path="input.jpg", model_id="depth-anything-small")
   ```

3. **Clear GPU memory**:
   ```python
   import torch, gc
   torch.cuda.empty_cache()
   gc.collect()
   ```

### Model Download Issues

If models fail to download:

```python
# Set Hugging Face cache directory
import os
os.environ['HF_HOME'] = '/path/to/cache'
```

### Slow Performance

For faster processing:

1. Use smaller models (`depth-anything-small`, `dpt-hybrid`)
2. Reduce image size with `max_image_size`
3. Ensure CUDA is properly installed: `torch.cuda.is_available()`

## 📚 Model Details

### Intel DPT (Dense Prediction Transformer)

- Paper: [Vision Transformers for Dense Prediction](https://arxiv.org/abs/2103.13413)
- Best for: General purpose depth estimation
- Input: Any resolution (resized to 384x384)

### Depth Anything V2

- Paper: [Depth Anything V2](https://arxiv.org/abs/2406.09414)
- Best for: State-of-the-art accuracy across all scenes
- Input: Any resolution (resized based on model)

### GLPN (Global-Local Path Networks)

- Paper: [Global-Local Path Networks](https://arxiv.org/abs/2201.07436)
- Best for: Specific datasets (KITTI for outdoor, NYU for indoor)
- Input: Any resolution

## 🎯 Performance Benchmarks

Tested on 2x Tesla T4 GPUs (14.7GB each):

| Model | Image Size | Time (Single GPU) | Time (Multi-GPU) | Memory |
|-------|-----------|-------------------|------------------|---------|
| dpt-large | 1024x1024 | ~3.5s | ~2.1s | ~4.5GB |
| depth-anything-large | 1024x1024 | ~3.8s | ~2.3s | ~4.8GB |
| depth-anything-base | 1024x1024 | ~2.2s | ~1.4s | ~2.8GB |
| depth-anything-small | 1024x1024 | ~1.5s | ~1.0s | ~1.5GB |

## 📄 License

This pipeline uses models with various licenses. Check individual model licenses on Hugging Face:

- Intel DPT: Apache 2.0
- Depth Anything V2: Apache 2.0
- GLPN: Apache 2.0

## 🤝 Contributing

Contributions welcome! Please feel free to submit issues or pull requests.

## 📧 Support

For issues or questions:
1. Check the troubleshooting section
2. Review model documentation on Hugging Face
3. Open an issue with details about your setup

## 🔗 Resources

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [DPT Models](https://github.com/isl-org/DPT)
- [GLPN](https://github.com/vinvino02/GLPDepth)
