# 🚀 Depth Estimation Quick Start

## Installation (30 seconds)

```bash
pip install torch transformers accelerate pillow matplotlib "numpy<2.0.0"
```

Or in Jupyter/Colab:
```python
!pip install -q torch transformers accelerate pillow matplotlib "numpy<2.0.0"
```

## Usage Examples

### 1. Simple Depth Estimation (Easiest)

```python
from simple_depth_estimation import simple_depth_estimation

# Just provide an image path!
simple_depth_estimation(
    image_path="photo.jpg",
    output_path="depth.png"
)
```

**Output**: `depth.png` (colorized depth map)

### 2. Jupyter/Colab Usage

```python
# Load the script
%run simple_depth_estimation.py

# Run on your image
simple_depth_estimation(
    image_path="/kaggle/input/images/photo.jpg",
    output_path="depth_output.png"
)
```

### 3. Multi-GPU with Best Model

```python
from multi_gpu_depth_estimation import estimate_depth_multi_gpu

# Use state-of-the-art Depth Anything V2
depth_array, depth_image = estimate_depth_multi_gpu(
    image_path="input.jpg",
    model_id="depth-anything-large",  # Best quality
    output_path="high_quality_depth.png",
    colormap="plasma"  # More vibrant colors
)
```

**Output**: 
- `high_quality_depth.png` (depth map)
- `high_quality_depth_comparison.png` (side-by-side)

### 4. Batch Processing

```bash
# Process entire folder
python batch_depth_estimation.py \
    --input-dir ./my_photos \
    --output-dir ./depth_maps
```

## Model Recommendations

### For Best Quality
```python
model_id="depth-anything-large"  # State-of-the-art
```

### For Speed
```python
model_id="depth-anything-small"  # Fastest
```

### For Balance
```python
model_id="dpt-large"  # Default, good quality
```

## Colormap Options

```python
colormap="viridis"  # Default, professional
colormap="plasma"   # Vibrant, high contrast
colormap="turbo"    # Rainbow-like
colormap="inferno"  # Dark to bright
```

## Common Use Cases

### Portrait Depth

```python
simple_depth_estimation(
    image_path="portrait.jpg",
    colormap="magma"  # Good for portraits
)
```

### Landscape Depth

```python
estimate_depth_multi_gpu(
    image_path="landscape.jpg",
    model_id="glpn-kitti",  # Trained on outdoor scenes
    colormap="turbo"
)
```

### Indoor Scene

```python
estimate_depth_multi_gpu(
    image_path="room.jpg",
    model_id="glpn-nyu",  # Trained on indoor scenes
    colormap="viridis"
)
```

## Memory Issues?

If you get "CUDA out of memory":

```python
# Option 1: Reduce image size
estimate_depth_multi_gpu(
    image_path="large_photo.jpg",
    max_image_size=512  # Limit to 512px
)

# Option 2: Use smaller model
simple_depth_estimation(
    image_path="photo.jpg",
    model_name="depth-anything/Depth-Anything-V2-Small-hf"
)

# Option 3: Clear GPU memory first
import torch, gc
torch.cuda.empty_cache()
gc.collect()
```

## That's It! 🎉

You're ready to estimate depth from images. Check `README.md` for more advanced options.
