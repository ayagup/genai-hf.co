"""
Simple Depth Estimation Example
Quick test for monocular depth estimation using Hugging Face models
"""

import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
import numpy as np
import os
import gc

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Memory optimization
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def simple_depth_estimation(
    image_path: str,
    output_path: str = "depth_map.png",
    model_name: str = "Intel/dpt-large",
    colormap: str = "viridis",
):
    """
    Estimate depth from a single image
    
    Args:
        image_path: Path to input image (local file or URL)
        output_path: Path to save depth map
        model_name: HuggingFace model name
        colormap: Matplotlib colormap for visualization
    """
    
    # Clear GPU memory from any previous runs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print("🧹 Cleared GPU memory cache\n")
    
    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if device == "cuda" else 0
    
    print(f"\n{'='*60}")
    print("Simple Depth Estimation")
    print(f"{'='*60}")
    print(f"Device: {device}")
    if num_gpus > 0:
        print(f"GPUs: {num_gpus}")
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"{'='*60}\n")
    
    # Load image
    print(f"Loading image: {image_path}")
    if image_path.startswith('http://') or image_path.startswith('https://'):
        # Load from URL
        import requests
        from io import BytesIO
        response = requests.get(image_path)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        image = Image.open(image_path).convert('RGB')
    
    print(f"Image size: {image.size[0]}x{image.size[1]}")
    
    # Load model and processor
    print(f"\nLoading model: {model_name}")
    print("(This will download the model on first run)\n")
    
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForDepthEstimation.from_pretrained(model_name)
    
    # Move to GPU with memory optimization
    if device == "cuda":
        if num_gpus > 1:
            print(f"🚀 Multi-GPU mode: distributing across {num_gpus} GPUs")
            # Use DataParallel for multi-GPU
            model = torch.nn.DataParallel(model)
            model = model.to(device)
        else:
            print(f"⚡ Single GPU mode")
            model = model.to(device)
    else:
        model = model.to(device)
    
    model.eval()
    
    print("\nEstimating depth...")
    
    # Prepare inputs
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
        predicted_depth = outputs.predicted_depth
    
    # Post-process
    prediction = predicted_depth.squeeze().cpu().numpy()
    
    # Normalize to 0-255
    depth_min = prediction.min()
    depth_max = prediction.max()
    normalized_depth = (prediction - depth_min) / (depth_max - depth_min)
    normalized_depth = (normalized_depth * 255).astype(np.uint8)
    
    print(f"Depth range: {depth_min:.2f} to {depth_max:.2f}")
    
    # Apply colormap
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    
    cmap = cm.get_cmap(colormap)
    colored_depth = cmap(normalized_depth / 255.0)
    colored_depth = (colored_depth[:, :, :3] * 255).astype(np.uint8)
    
    # Save
    depth_image = Image.fromarray(colored_depth)
    
    # Resize to match input image size
    depth_image = depth_image.resize(image.size, Image.LANCZOS)
    depth_image.save(output_path)
    
    print(f"\n✅ Success!")
    print(f"Depth map saved to: {output_path}")
    print(f"Output size: {depth_image.size[0]}x{depth_image.size[1]}\n")
    
    return normalized_depth, depth_image


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Simple Depth Estimation')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--output', type=str, default='depth_map.png',
                        help='Output depth map path')
    parser.add_argument('--model', type=str, default='Intel/dpt-large',
                        help='Model name (Intel/dpt-large, Intel/dpt-hybrid-midas, etc.)')
    parser.add_argument('--colormap', type=str, default='viridis',
                        help='Matplotlib colormap (viridis, plasma, inferno, magma)')
    
    args = parser.parse_args()
    
    try:
        simple_depth_estimation(
            image_path=args.image,
            output_path=args.output,
            model_name=args.model,
            colormap=args.colormap,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
